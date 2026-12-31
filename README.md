# Inkwell: AI Blog Studio

Turn a single topic into a finished technical blog post. Inkwell decides whether web research is needed, plans an outline, writes the sections in parallel and adds diagrams.

## Features

- Research routing with three modes: closed book, hybrid and open book
- Web research with Tavily
- Structured outline of 5 to 9 sections
- Parallel section writing with LangGraph
- Up to 3 generated images (Cloudflare FLUX.1 schnell)
- Streamlit interface with live progress, outline, sources and Markdown download

## How it works

```mermaid
flowchart LR
    A[Topic] --> B[Router]
    B -->|research needed| C[Research]
    B -->|no research| D[Planner]
    C --> D
    D --> E[Section writers in parallel]
    E --> F[Merge]
    F --> G[Plan images]
    G --> H[Generate images and save]
```

## Tech stack

Python, LangGraph, LangChain, Google Gemini, Tavily, Cloudflare Workers AI, Pydantic and Streamlit.

## Project structure

```
.
├── backend1.py        # LangGraph pipeline
├── frontend.py        # Streamlit app
├── .env               # API keys (do not commit)
└── generated_blogs/   # Created when you generate an article
    └── images/
```

## Setup

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install streamlit langgraph langchain-core langchain-google-genai langchain-community tavily-python pydantic requests python-dotenv
```

Create a `.env` file in the project folder:

```env
GOOGLE_API_KEY=your_key
TAVILY_API_KEY=your_key
CLOUDFLARE_ACCOUNT_ID=your_account_id
CLOUDFLARE_API_TOKEN=your_token
```

| Variable | Needed for | If missing |
|---|---|---|
| `GOOGLE_API_KEY` | Planning and writing | The app does not start |
| `TAVILY_API_KEY` | Web research | Research is skipped |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Images | A failure note replaces each image |

## Usage

Web app:

```bash
streamlit run frontend.py
```

Command line:

```bash
python backend1.py
```

Articles are saved as Markdown in `generated_blogs/`.

## Limitations

- Generated text can contain mistakes. Check facts and links before publishing.
- Images are reused if a file with the same name already exists.
- Session history is lost when the browser session ends.