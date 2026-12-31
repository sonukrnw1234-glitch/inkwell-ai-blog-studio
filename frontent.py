"""Premium Streamlit UI for the LangGraph blog writer.  Run: streamlit run frontend.py"""
import re
import time
from datetime import date
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Inkwell · AI Blog Studio", page_icon="✒️", layout="wide")

from backend import app  # rename if your backend file has another name

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=Manrope:wght@400;600;700&display=swap');
.stApp { background: radial-gradient(900px 420px at 75% -10%, #1d2a4a 0%, #0c1222 65%); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea { font-family: 'Manrope', sans-serif; }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Fraunces', Georgia, serif; font-weight: 600; }
.block-container { max-width: 1120px; padding-top: 3.5rem; }
.hero h1 { font-size: clamp(2.4rem, 5vw, 4.2rem); line-height: 1.05; margin: 0;
  background: linear-gradient(100deg, #f7e7bd, #c9a24b 55%, #f1dca0);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: #aab3c8; font-size: 1.1rem; max-width: 58ch; margin: .8rem 0 1.8rem; }
[data-testid="stSidebar"] { border-right: 1px solid #c9a24b33; }
[data-testid="stMetric"] { border-top: 1px solid #c9a24b; padding-top: .7rem; }
[data-testid="stMetricValue"] { font-family: 'Fraunces', serif; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
  background: linear-gradient(100deg, #e9d191, #c9a24b); color: #0c1222; border: 0; font-weight: 700; }
.stButton button:hover { border-color: #c9a24b; }
</style>
""", unsafe_allow_html=True)

STEPS = {"router": "Choosing research strategy", "research": "Researching the web",
         "orchestrator": "Planning the outline", "worker": "Writing sections",
         "reducer": "Assembling the article"}
EXAMPLES = ["State of Multimodal LLMs in 2026", "How RAG works, from scratch",
            "Kafka vs RabbitMQ for event-driven apps"]

st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("topic", "")


def set_topic(value: str):
    st.session_state.topic = value


def open_article(item: dict):
    st.session_state.result = item


def show_article(container, markdown: str):
    """Render Markdown, loading local images with st.image."""
    parts = re.split(r"!\[([^\]]*)\]\(images/([^)]+)\)", markdown)
    container.markdown(parts[0])
    for alt, name, text in zip(parts[1::3], parts[2::3], parts[3::3]):
        path = Path("generated_blogs/images") / name
        if path.exists():
            container.image(str(path))
        else:
            container.caption(f"Image not found: {alt}")
        container.markdown(text)


def generate(topic: str):
    # Must contain the keys the backend nodes read
    state = {
        "topic": topic,
        "mode": "closed_book",
        "needs_research": False,
        "queries": [],
        "max_results_per_query": 5,
        "evidence": [],
        "plan": None,
        "as_of": date.today().isoformat(),
        "recency_days": 3650,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }
    start = time.time()
    with st.status("Choosing research strategy…", expanded=True) as status:
        bar = st.progress(0.0)
        try:
            # "updates" yields each node's output as soon as that node finishes
            for chunk in app.stream(state, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "worker":
                        state["sections"] += update["sections"]
                        done, total = len(state["sections"]), len(state["plan"].tasks)
                        bar.progress(min(0.45 + 0.5 * done / total, 0.95))
                        title = next(t.title for t in state["plan"].tasks
                                     if t.id == update["sections"][0][0])
                        st.write(f"✓ Section {done} of {total} written: {title}")
                        if done == total:
                            status.update(label=STEPS["reducer"] + "…")
                        continue
                    state.update(update or {})
                    if node == "router":
                        bar.progress(0.1)
                        st.write(f"✓ Mode: {state['mode'].replace('_', ' ')}")
                        status.update(label=STEPS["research" if state["needs_research"] else "orchestrator"] + "…")
                    elif node == "research":
                        bar.progress(0.3)
                        st.write(f"✓ Found {len(state['evidence'])} sources")
                        status.update(label=STEPS["orchestrator"] + "…")
                    elif node == "orchestrator":
                        bar.progress(0.45)
                        st.write(f"✓ Outline ready with {len(state['plan'].tasks)} sections")
                        status.update(label=STEPS["worker"] + "…")
        except Exception as exc:
            status.update(label="Generation stopped", state="error")
            st.error("Generation failed. Details below.")
            st.exception(exc)
            return
        bar.progress(1.0)
        status.update(label="Article ready", state="complete", expanded=False)
    state["seconds"] = time.time() - start
    st.session_state.result = state
    st.session_state.history.insert(0, state)


with st.sidebar:
    st.markdown("## ✒️ Inkwell")
    st.caption("Your research-backed writing studio")
    st.markdown("### This session")
    # Filled at the end of the script so new articles appear immediately
    history_box = st.container()

st.markdown("""<div class="hero"><h1>From a single topic<br>to a finished article.</h1>
<p>Inkwell decides what needs research, plans the outline, and writes every section in parallel.</p></div>""",
            unsafe_allow_html=True)

topic = st.text_input("Topic", key="topic", placeholder="What should we write about?")
for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(example, on_click=set_topic, args=(example,))

if st.button("Write article", type="primary"):
    if topic.strip():
        generate(topic.strip())
    else:
        st.warning("Enter a topic first.")

with history_box:
    if not st.session_state.history:
        st.caption("Finished articles will appear here.")
    for i, item in enumerate(st.session_state.history):
        st.button(item["plan"].blog_title, key=f"h{i}", on_click=open_article, args=(item,))

res = st.session_state.result
if res:
    plan, final, evidence = res["plan"], res["final"], res["evidence"]
    words = len(final.split())
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words", f"{words:,}")
    c2.metric("Reading time", f"{max(1, round(words / 220))} min")
    c3.metric("Sources", len(evidence))
    c4.metric("Generated in", f"{res['seconds']:.0f}s")

    article, outline, sources, raw = st.tabs(["Article", "Outline", "Sources", "Markdown"])
    with article:
        _, mid, _ = st.columns([1, 6, 1])
        show_article(mid, final)
    with outline:
        st.caption(f"For {plan.audience} · Tone: {plan.tone}")
        for t in sorted(plan.tasks, key=lambda t: t.id):
            with st.expander(f"{t.title}  ({t.target_words} words)"):
                st.write(t.goal)
                st.markdown("\n".join(f"- {b}" for b in t.bullets))
    with sources:
        if not evidence:
            st.info("No web sources were used for this article.")
        for e in evidence:
            with st.container(border=True):
                st.markdown(f"**{e.title}**")
                if e.snippet:
                    st.write(e.snippet)
                st.caption(e.published_at or "Date unknown")
                st.link_button("Open source", e.url)
    with raw:
        st.code(final, language="markdown", wrap_lines=True)

    slug = re.sub(r"[^a-z0-9]+", "-", plan.blog_title.lower()).strip("-") or "article"
    st.download_button("Download Markdown", final, f"{slug}.md", "text/markdown", type="primary")