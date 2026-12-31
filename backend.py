
from __future__ import annotations

import operator
import os
import re
import base64
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI


# ============================================================
# 1. ENVIRONMENT AND LLM
# ============================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing in .env")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.3,
    google_api_key=GOOGLE_API_KEY
)


# ============================================================
# 2. PYDANTIC SCHEMAS
# ============================================================

class Task(BaseModel):
    id: int
    title: str

    goal: str = Field(
        ...,
        description="One sentence describing what the reader should understand."
    )

    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6
    )

    target_words: int = Field(
        ...,
        ge=120,
        le=550
    )

    tags: List[str] = Field(default_factory=list)

    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str

    blog_kind: Literal[
        "explainer",
        "tutorial",
        "news_roundup",
        "comparison",
        "system_design"
    ] = "explainer"

    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str

    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool

    mode: Literal[
        "closed_book",
        "hybrid",
        "open_book"
    ]

    reason: str

    queries: List[str] = Field(default_factory=list)

    max_results_per_query: int = 5


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(
        default_factory=list
    )


class ImageSpec(BaseModel):
    placeholder: str
    filename: str

    alt: str
    caption: str

    prompt: str

    size: Literal[
        "1024x1024",
        "1024x1536",
        "1536x1024"
    ] = "1024x1024"

    quality: Literal[
        "low",
        "medium",
        "high"
    ] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str

    images: List[ImageSpec] = Field(
        default_factory=list
    )


# ============================================================
# 3. LANGGRAPH STATE
# ============================================================

class State(TypedDict):
    topic: str

    # Routing and research
    mode: str
    needs_research: bool
    queries: List[str]
    max_results_per_query: int

    evidence: List[EvidenceItem]

    # Blog plan
    plan: Optional[Plan]

    # Date and recency
    as_of: str
    recency_days: int

    # Parallel workers
    sections: Annotated[
        List[tuple[int, str]],
        operator.add
    ]

    # Image reducer
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    # Final output
    final: str


# ============================================================
# 4. ROUTER NODE
# ============================================================

ROUTER_SYSTEM = """
You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:

1. closed_book:
   Evergreen concepts.
   No research required.

2. hybrid:
   Evergreen topics requiring current examples,
   tools, frameworks or models.

3. open_book:
   Latest news, weekly updates, pricing,
   policies and volatile information.

Rules:

If research is required:
- Generate 3-10 useful search queries.
- Queries must be specific and relevant.
- For weekly news, focus on the last 7 days.

Return structured output.
"""


def router_node(state: State) -> dict:

    decider = llm.with_structured_output(
        RouterDecision
    )

    decision = decider.invoke([
        SystemMessage(content=ROUTER_SYSTEM),

        HumanMessage(
            content=(
                f"Topic: {state['topic']}\n"
                f"As-of date: {state['as_of']}"
            )
        )
    ])

    if decision.mode == "open_book":
        recency_days = 7

    elif decision.mode == "hybrid":
        recency_days = 45

    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
        "max_results_per_query": decision.max_results_per_query
    }


def route_next(state: State) -> str:

    if state["needs_research"]:
        return "research"

    return "orchestrator"


# ============================================================
# 5. TAVILY RESEARCH
# ============================================================

def tavily_search(
    query: str,
    max_results: int = 5
) -> List[dict]:

    if not TAVILY_API_KEY:
        print("TAVILY_API_KEY missing. Skipping research.")
        return []

    try:

        from langchain_community.tools.tavily_search import (
            TavilySearchResults
        )

        tool = TavilySearchResults(
            max_results=max_results,
            tavily_api_key=TAVILY_API_KEY
        )

        results = tool.invoke({
            "query": query
        })

        output = []

        for item in results or []:

            output.append({
                "title": item.get("title") or "",
                "url": item.get("url") or "",
                "snippet": (
                    item.get("content")
                    or item.get("snippet")
                    or ""
                ),
                "published_at": (
                    item.get("published_date")
                    or item.get("published_at")
                ),
                "source": item.get("source")
            })

        return output

    except Exception as e:

        print(f"Tavily search error: {e}")

        return []


def iso_to_date(value: Optional[str]) -> Optional[date]:

    if not value:
        return None

    try:
        return date.fromisoformat(value[:10])

    except (ValueError, TypeError):
        return None


RESEARCH_SYSTEM = """
You are an expert research synthesizer.

Convert raw web search results into EvidenceItem objects.

Rules:

- Only include results with valid non-empty URLs.
- Prefer authoritative and relevant sources.
- Normalize publication dates to YYYY-MM-DD.
- Never guess publication dates.
- Keep snippets short.
- Remove duplicate URLs.

Return structured output.
"""


def research_node(state: State) -> dict:

    queries = (state.get("queries") or [])[:10]

    raw_results = []

    max_results = state.get(
        "max_results_per_query", 5
    )

    for query in queries:

        results = tavily_search(
            query,
            max_results=max_results
        )

        raw_results.extend(results)

    if not raw_results:

        print("No research results found.")

        return {
            "evidence": []
        }

    extractor = llm.with_structured_output(
        EvidencePack
    )

    pack = extractor.invoke([

        SystemMessage(content=RESEARCH_SYSTEM),

        HumanMessage(
            content=(
                f"As-of date: {state['as_of']}\n"
                f"Recency days: {state['recency_days']}\n\n"
                f"Raw results:\n{raw_results}"
            )
        )

    ])

    # Deduplicate URLs
    deduplicated = {}

    for evidence in pack.evidence:

        if evidence.url:

            deduplicated[evidence.url] = evidence

    evidence_list = list(
        deduplicated.values()
    )

    # Filter old news for open_book mode
    if state.get("mode") == "open_book":

        as_of = date.fromisoformat(
            state["as_of"]
        )

        cutoff = as_of - timedelta(
            days=int(state["recency_days"])
        )

        evidence_list = [

            item
            for item in evidence_list

            if (
                (published := iso_to_date(
                    item.published_at
                ))
                is not None
                and published >= cutoff
            )

        ]

    return {
        "evidence": evidence_list
    }


# ============================================================
# 6. ORCHESTRATOR / BLOG PLANNER
# ============================================================

ORCH_SYSTEM = """
You are a senior technical writer and developer advocate.

Create an actionable outline for a technical blog.

Requirements:

- Create 5-9 tasks.
- Each task must contain:
  goal, 3-6 bullets and target_words.
- Tags are flexible.

Grounding:

closed_book:
- Write evergreen content.

hybrid:
- Use provided evidence for current examples.
- Mark research tasks with requires_research=True.
- Mark citation tasks with requires_citations=True.

open_book:
- Set blog_kind="news_roundup".
- Focus on news, events and implications.
- Do not invent events.
- If evidence is weak, mention the limitations.

Return structured Plan output.
"""


def orchestrator_node(state: State) -> dict:

    planner = llm.with_structured_output(
        Plan
    )

    mode = state.get(
        "mode", "closed_book"
    )

    evidence = state.get(
        "evidence", []
    )

    forced_kind = (
        "news_roundup"
        if mode == "open_book"
        else None
    )

    plan = planner.invoke([

        SystemMessage(content=ORCH_SYSTEM),

        HumanMessage(
            content=(
                f"Topic: {state['topic']}\n"
                f"Mode: {mode}\n"
                f"As-of: {state['as_of']}\n"
                f"Recency: {state['recency_days']} days\n"
                f"Forced kind: {forced_kind}\n\n"
                f"Evidence:\n"
                f"{[e.model_dump() for e in evidence][:16]}"
            )
        )

    ])

    if forced_kind:

        plan.blog_kind = "news_roundup"

    print(f"\nBlog plan created: {plan.blog_title}")

    return {
        "plan": plan
    }


# ============================================================
# 7. FANOUT
# ============================================================

def fanout(state: State):

    plan = state["plan"]

    if plan is None:
        raise ValueError("Blog plan is missing.")

    sends = []

    for task in plan.tasks:

        sends.append(

            Send(
                "worker",

                {
                    "task": task.model_dump(),

                    "topic": state["topic"],

                    "mode": state["mode"],

                    "as_of": state["as_of"],

                    "recency_days": state["recency_days"],

                    "plan": plan.model_dump(),

                    "evidence": [
                        e.model_dump()
                        for e in state.get("evidence", [])
                    ]
                }
            )

        )

    return sends


# ============================================================
# 8. PARALLEL WORKER
# ============================================================

WORKER_SYSTEM = """
You are a senior technical writer.

Write ONE section of a technical blog in Markdown.

Requirements:

- Cover every bullet in order.
- Follow the target word count.
- Output only Markdown.
- Start with ## Section Title.

Scope:

If blog_kind is news_roundup:
- Do not write tutorials.
- Focus on events and implications.

Grounding:

If mode is open_book:
- Do not invent company, model, funding or policy claims.
- Use ONLY the provided evidence URLs.
- Attach Markdown links to supported claims.
- If information is unavailable, say:
  "Not found in provided sources."

If requires_citations is true:
- Cite provided evidence URLs for external claims.

If requires_code is true:
- Include at least one minimal code snippet.
"""


def worker_node(payload: dict) -> dict:

    task = Task(
        **payload["task"]
    )

    plan = Plan(
        **payload["plan"]
    )

    evidence = [

        EvidenceItem(**item)

        for item in payload.get("evidence", [])

    ]

    bullets_text = "\n- " + "\n- ".join(
        task.bullets
    )

    evidence_text = "\n".join(

        f"- {item.title} | "
        f"{item.url} | "
        f"{item.published_at or 'date unknown'}"

        for item in evidence[:20]

    )

    print(f"Writing section: {task.title}")

    response = llm.invoke([

        SystemMessage(
            content=WORKER_SYSTEM
        ),

        HumanMessage(
            content=(

                f"Blog title: {plan.blog_title}\n"

                f"Audience: {plan.audience}\n"

                f"Tone: {plan.tone}\n"

                f"Blog kind: {plan.blog_kind}\n"

                f"Constraints: {plan.constraints}\n"

                f"Topic: {payload['topic']}\n"

                f"Mode: {payload['mode']}\n"

                f"As-of: {payload['as_of']}\n"

                f"Recency days: {payload['recency_days']}\n\n"

                f"Section title: {task.title}\n"

                f"Goal: {task.goal}\n"

                f"Target words: {task.target_words}\n"

                f"Tags: {task.tags}\n"

                f"Requires research: {task.requires_research}\n"

                f"Requires citations: {task.requires_citations}\n"

                f"Requires code: {task.requires_code}\n"

                f"Bullets:{bullets_text}\n\n"

                f"Evidence (ONLY cite these URLs):\n"
                f"{evidence_text}"

            )
        )

    ])

    section_md = response.content

    # Handle non-string response content safely
    if not isinstance(section_md, str):

        section_md = str(section_md)

    section_md = section_md.strip()

    return {
        "sections": [
            (task.id, section_md)
        ]
    }


# ============================================================
# 9. REDUCER: MERGE CONTENT
# ============================================================

def merge_content(state: State) -> dict:

    plan = state["plan"]

    if plan is None:

        raise ValueError(
            "merge_content called without a plan."
        )

    ordered_sections = [

        markdown

        for _, markdown in sorted(
            state["sections"],
            key=lambda item: item[0]
        )

    ]

    body = "\n\n".join(
        ordered_sections
    ).strip()

    merged_md = (
        f"# {plan.blog_title}\n\n"
        f"{body}\n"
    )

    return {
        "merged_md": merged_md
    }


# ============================================================
# 10. IMAGE PLANNER
# ============================================================

DECIDE_IMAGES_SYSTEM = """
You are an expert technical editor.

Decide whether diagrams or images improve this blog.

Rules:

- Maximum 3 images.
- Every image must improve understanding.
- Prefer technical diagrams and architecture illustrations.
- Avoid decorative images.
- Use exact placeholders:

[[IMAGE_1]]
[[IMAGE_2]]
[[IMAGE_3]]

If no image is needed:
- Keep the Markdown unchanged.
- Return an empty images list.

Every ImageSpec must include:
placeholder, filename, alt, caption and prompt.

Return GlobalImagePlan.
"""


def decide_images(state: State) -> dict:

    planner = llm.with_structured_output(
        GlobalImagePlan
    )

    plan = state["plan"]

    if plan is None:
        raise ValueError("Plan is missing.")

    image_plan = planner.invoke([

        SystemMessage(
            content=DECIDE_IMAGES_SYSTEM
        ),

        HumanMessage(
            content=(
                f"Blog kind: {plan.blog_kind}\n"
                f"Topic: {state['topic']}\n\n"
                f"Insert useful image placeholders.\n\n"
                f"{state['merged_md']}"
            )
        )

    ])

    # Enforce maximum of 3 images
    images = image_plan.images[:3]

    return {

        "md_with_placeholders":
            image_plan.md_with_placeholders,

        "image_specs": [
            item.model_dump()
            for item in images
        ]

    }


# ============================================================
# 11. CLOUDFLARE IMAGE GENERATION
# ============================================================

def cloudflare_generate_image_bytes(
    prompt: str
) -> bytes:

    if not CLOUDFLARE_ACCOUNT_ID:

        raise ValueError(
            "CLOUDFLARE_ACCOUNT_ID is missing."
        )

    if not CLOUDFLARE_API_TOKEN:

        raise ValueError(
            "CLOUDFLARE_API_TOKEN is missing."
        )

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/"
        "@cf/black-forest-labs/flux-1-schnell"
    )

    response = requests.post(

        url,

        headers={
            "Authorization": (
                f"Bearer {CLOUDFLARE_API_TOKEN}"
            )
        },

        json={
            "prompt": prompt
        },

        timeout=180

    )

    response.raise_for_status()

    # Cloudflare may return the image directly
    content_type = response.headers.get(
        "content-type", ""
    )

    if "image/" in content_type:

        return response.content

    # Also support JSON/base64 responses
    result = response.json()

    if not result.get("success"):

        raise RuntimeError(
            f"Cloudflare error: {result.get('errors')}"
        )

    image_data = result.get(
        "result", {}
    ).get("image")

    if not image_data:

        raise ValueError(
            "Cloudflare response does not contain image data."
        )

    return base64.b64decode(
        image_data
    )


# ============================================================
# 12. HELPER FUNCTIONS
# ============================================================

def safe_slug(title: str) -> str:

    value = title.strip().lower()

    value = re.sub(
        r"[^a-z0-9 _-]+",
        "",
        value
    )

    value = re.sub(
        r"\s+",
        "_",
        value
    )

    return value.strip("_") or "blog"


# ============================================================
# 13. GENERATE AND PLACE IMAGES
# ============================================================

def generate_and_place_images(
    state: State
) -> dict:

    plan = state["plan"]

    if plan is None:
        raise ValueError("Plan is missing.")

    markdown = (
        state.get("md_with_placeholders")
        or state["merged_md"]
    )

    image_specs = state.get(
        "image_specs", []
    )

    output_dir = Path("generated_blogs")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    images_dir = output_dir / "images"

    images_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # No images requested
    if not image_specs:

        filename = (
            f"{safe_slug(plan.blog_title)}.md"
        )

        output_path = output_dir / filename

        output_path.write_text(
            markdown,
            encoding="utf-8"
        )

        return {
            "final": markdown
        }

    # Generate images
    for spec in image_specs:

        placeholder = spec["placeholder"]

        # Prevent directory traversal
        filename = Path(
            spec["filename"]
        ).name

        if not filename.lower().endswith(
            (".png", ".jpg", ".jpeg")
        ):
            filename += ".png"

        image_path = images_dir / filename

        try:

            if not image_path.exists():

                print(
                    f"Generating image: {filename}"
                )

                image_bytes = (
                    cloudflare_generate_image_bytes(
                        spec["prompt"]
                    )
                )

                image_path.write_bytes(
                    image_bytes
                )

            image_markdown = (

                f"![{spec['alt']}]"
                f"(images/{filename})\n\n"

                f"*{spec['caption']}*"

            )

            markdown = markdown.replace(
                placeholder,
                image_markdown
            )

        except Exception as error:

            print(
                f"Image generation failed: {error}"
            )

            fallback = (

                f"> **IMAGE GENERATION FAILED**\n>\n"

                f"> Caption: {spec.get('caption', '')}\n>\n"

                f"> Alt: {spec.get('alt', '')}\n>\n"

                f"> Error: {error}\n"

            )

            markdown = markdown.replace(
                placeholder,
                fallback
            )

    # Save final Markdown
    filename = (
        f"{safe_slug(plan.blog_title)}.md"
    )

    output_path = output_dir / filename

    output_path.write_text(
        markdown,
        encoding="utf-8"
    )

    print(
        f"\nBlog saved: {output_path}"
    )

    return {
        "final": markdown
    }


# ============================================================
# 14. BUILD REDUCER SUBGRAPH
# ============================================================

reducer_graph = StateGraph(State)

reducer_graph.add_node(
    "merge_content",
    merge_content
)

reducer_graph.add_node(
    "decide_images",
    decide_images
)

reducer_graph.add_node(
    "generate_and_place_images",
    generate_and_place_images
)

reducer_graph.add_edge(
    START,
    "merge_content"
)

reducer_graph.add_edge(
    "merge_content",
    "decide_images"
)

reducer_graph.add_edge(
    "decide_images",
    "generate_and_place_images"
)

reducer_graph.add_edge(
    "generate_and_place_images",
    END
)

reducer_subgraph = reducer_graph.compile()


# ============================================================
# 15. BUILD MAIN LANGGRAPH
# ============================================================

graph = StateGraph(State)

graph.add_node(
    "router",
    router_node
)

graph.add_node(
    "research",
    research_node
)

graph.add_node(
    "orchestrator",
    orchestrator_node
)

graph.add_node(
    "worker",
    worker_node
)

graph.add_node(
    "reducer",
    reducer_subgraph
)


# Main edges
graph.add_edge(
    START,
    "router"
)

graph.add_conditional_edges(
    "router",
    route_next,
    {
        "research": "research",
        "orchestrator": "orchestrator"
    }
)

graph.add_edge(
    "research",
    "orchestrator"
)

# Parallel worker execution
graph.add_conditional_edges(
    "orchestrator",
    fanout,
    ["worker"]
)

graph.add_edge(
    "worker",
    "reducer"
)

graph.add_edge(
    "reducer",
    END
)


# Compile application
app = graph.compile()


# ============================================================
# 16. RUN BLOG GENERATOR
# ============================================================

def generate_blog(topic: str) -> dict:

    initial_state = {

        "topic": topic,

        "mode": "closed_book",

        "needs_research": False,

        "queries": [],

        "max_results_per_query": 5,

        "evidence": [],

        "plan": None,

        # IMPORTANT: This fixes KeyError: 'as_of'
        "as_of": date.today().isoformat(),

        "recency_days": 3650,

        "sections": [],

        "merged_md": "",

        "md_with_placeholders": "",

        "image_specs": [],

        "final": ""

    }

    print("\nStarting AI Blog Generator...\n")

    result = app.invoke(
        initial_state
    )

    print("\nBlog generation completed!\n")

    return result


if __name__ == "__main__":

    topic = input(
        "Enter your blog topic: "
    )

    result = generate_blog(topic)

    print("\n" + "=" * 60)

    print("FINAL BLOG")

    print("=" * 60)

    print(result["final"])
