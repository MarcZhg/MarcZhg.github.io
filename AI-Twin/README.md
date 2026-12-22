---
title: AI Twin
emoji: 🤖
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: API behind Marc's AI digital twin
---

# AI Twin

A chatbot that acts as my **digital twin**: visitors to my portfolio ask it about my background, skills and projects, and it answers in my name, using my CV and summary, plus a Markdown knowledge base about me (`data/knowledge/`) for details.

This folder is the **backend**: a FastAPI service hosted on a Hugging Face Space. The chat interface lives in the portfolio itself (`chat.js`, `chat.css` at the repository root): a floating widget on the home page and a full-page chat on `twin.html`.

## Features

- **Grounded answers (RAG)**: the knowledge base in `data/knowledge/` is split into chunks, embedded and indexed in an in-memory Chroma collection when the server starts. My CV (`data/cv.pdf`, parsed with `pypdf`) and summary (`data/summary.txt`) stay in the system prompt; the model searches the knowledge base only when a question goes beyond them, and is told never to make up an answer.
- **Tool calling** (OpenAI Chat Completions):
  - `record_user_details`: notifies me when a visitor leaves an email to get in touch.
  - `search_knowledge`: searches the knowledge base and returns the closest passages with their source file.
  - `record_unknown_question`: notifies me of every question the twin could not answer, so I can improve the knowledge base.
- **LLM as a judge**: a second model, from another provider (Anthropic), reviews each reply against my CV, my summary and the knowledge base passages the twin found; a rejected reply is regenerated once with the judge's feedback.
- **Guardrails**: request validation with Pydantic, per-IP rate limiting, message and history size limits, CORS restricted to the portfolio, error responses that never leak internal details.

## Architecture

```
 Browser: marczhg.github.io                     Hugging Face Space (free, ZeroGPU)
┌─────────────────────────────┐               ┌──────────────────────────────────────────┐
│ chat.js / chat.css          │  POST /chat   │ app.py      Space entry point            │
│  floating widget + twin.html│──────────────►│   └ mounts a Gradio stub (GPU requirement)│
│  history in sessionStorage  │◄──────────────│ api.py      HTTP adapter                 │
│  safe markdown rendering    │  {"answer"}   │   validation, CORS, HTTP error mapping   │
└─────────────────────────────┘  GET /health  │ twin.py     core, framework-agnostic     │
                                              │   rate limit → agent loop → judge        │
                                              └───────┬──────────────────┬───────────────┘
                                                      ▼                  ▼
                                               OpenAI (answers,    Anthropic (judge)
                                               tool calls)         + ntfy notifications
```

Request flow for `POST /chat`:

1. **`api.py`** validates the body against a Pydantic contract (roles limited to `user` / `assistant`, size limits). Invalid requests get a 422 before any code runs.
2. **`twin.py`** applies the per-IP rate limit, keeps the last 20 history messages, and runs the agent loop: call the model, execute tool calls (including `search_knowledge` when the CV and summary are not enough), call again (at most 5 rounds).
3. **`judge.py`** reviews the answer, with the passages found by the searches. If it is rejected, the twin answers again once, with the judge's feedback in its prompt; if that fails too, it declines politely.
4. Failures are raised as domain exceptions (`RateLimited`, `Unavailable`...) and translated into HTTP codes by `api.py`.

## Design decisions

These are the choices I made and why, including the trade-offs I accepted.

### A framework-agnostic core, thin adapters
`twin.py` holds all the logic and knows nothing about HTTP: it takes plain Python values and raises domain exceptions. The web layer (`api.py`) only translates: JSON to Python, exceptions to status codes. This is a light version of the *ports and adapters* (hexagonal) architecture.

It paid off during the migration from Gradio to FastAPI: I first extracted the core behind the existing Gradio UI (behavior unchanged), then added the FastAPI adapter next to it, and both ran side by side until the switch. No business logic was rewritten.

### My own API and UI instead of an embedded Gradio app
The first version was a Gradio app embedded in the portfolio through an iframe. It worked, but the chat looked foreign to the site and I had no control over the UX. Exposing a small JSON API lets the portfolio own the interface (a widget in the site's design system, a full-page view, conversation kept across pages), and the same endpoint could serve other clients later.

### From the whole context in the prompt to RAG
The first version had no RAG: the knowledge base was one CV and one summary, small enough to put in the system prompt, so the model saw every fact every time. Once the knowledge base grew to one Markdown file per school, job, project and skill area, it no longer fit that way. The CV and summary stay in the prompt, so most questions get answered without a search (one model call fewer), and the twin retrieves deeper details through an optional `search_knowledge` tool. The index is rebuilt in memory at every start: the corpus is small, so it takes seconds, and the index can never be out of date.

### Never trust the client
With Gradio, the conversation history was managed server-side. Now the browser sends it, so anyone can forge it, for example injecting a fake `system` message. The API rejects any role other than `user` / `assistant`, caps message and history sizes, and the core re-checks its own limits (defense in depth). On the front end, model output is HTML-escaped before a minimal markdown renderer runs, and only `http(s)` / `mailto` links are allowed, to prevent XSS.

CORS is configured with an explicit origin list, but it is not treated as security: it only stops other websites from using the bot from their visitors' browsers. Scripts ignore it; validation and rate limiting are what protect the API.

### Errors are typed, details stay on the server
Error responses share FastAPI's `{"detail": ...}` format with the right status code (422, 429 with `Retry-After`, 503), so the front end picks the message to display from the code. The underlying cause (an OpenAI authentication error, for example) is chained with `raise ... from` and logged, never sent to the client.

### Synchronous endpoints on purpose
The OpenAI and Anthropic SDK calls are blocking. Routes are plain `def`, so FastAPI runs them in a thread pool; with `async def` a single slow model call would freeze the event loop for every visitor, health checks included.

### Hosting under a free-tier constraint
On a free Hugging Face account, Docker Spaces are no longer available: the only Spaces that run a server are Gradio Spaces on ZeroGPU, and ZeroGPU only starts if a `@spaces.GPU` function is wired to a Gradio event. Rather than pay for a plan or move to another host, `app.py` mounts a minimal Gradio page containing that (never called) stub inside the FastAPI app and serves everything with uvicorn. The Space is a Gradio Space in name only.

A second pitfall came with RAG: ZeroGPU patches torch as soon as it is installed, and the Space stopped starting ("No @spaces.GPU function detected during startup"). The embeddings are computed with fastembed instead (the same all-MiniLM-L6-v2 model exported to ONNX, run on CPU by ONNX Runtime), so torch is not a dependency at all. It also removed several GB of CUDA packages from the build.

One pitfall surfaced only in production: Spaces enable Gradio's server-side rendering, whose Node server grabs the first free port from 7860 while the page is mounted, before uvicorn binds it. It went unnoticed locally because Windows lets `0.0.0.0:7860` and `127.0.0.1:7860` coexist, whereas Linux refuses the second bind. The stub is mounted with `ssr_mode=False`.

The cost is a heavy dependency (Gradio) used only to boot, and reliance on platform behavior that may change. The core and the API do not depend on it: the `Dockerfile` runs the same API on any container host, as an escape hatch.

### Known limitations and next steps
- **Rate limiting is in memory**: it resets when the Space restarts and would not be shared across several processes. A shared store (Redis) would fix both if traffic required it.
- **The client IP comes from `X-Forwarded-For`**, whose first value can be forged by the client to bypass the rate limit. The fix is to trust only the entry added by the platform's proxy.
- **No streaming**: the judge needs the complete answer before it can approve it, so answers arrive in one piece. Streaming would mean judging after the fact or dropping the judge for some replies.
- **Cold starts**: a free Space sleeps when idle. The front end calls `/health` as soon as a visitor shows interest (hovering the widget) to boot it early, and shows a "waking up" status.
- **Tests**: a pytest suite covers the RAG pipeline and the agent loop (fake embeddings, fake OpenAI client); the HTTP layer is still checked by hand, the next step is `TestClient` tests with a fake `Twin`.
- **No retrieval evaluation yet**: search quality was checked on a few questions by hand. A small set of questions with their expected source file would measure it and catch regressions when the knowledge base changes.
- **Startup time**: the embedding model (about 90 MB) is downloaded and the index rebuilt at every start, which adds a few seconds to cold starts.

## API

| Method | Path      | Body                                 | Response           |
|--------|-----------|--------------------------------------|--------------------|
| GET    | `/health` | none                                 | `{"status": "ok"}` |
| POST   | `/chat`   | `{"message": str, "history": [...]}` | `{"answer": str}`  |

`history` is a list of `{"role": "user" | "assistant", "content": str}` (at most 50 items; the core uses the last 20). Errors:

| Code | Meaning                                         |
|------|-------------------------------------------------|
| 422  | invalid request (empty or too long message...)  |
| 429  | rate limit reached (30 messages/hour per IP)    |
| 503  | the language model is unavailable               |

Interactive docs at `/docs` once the server runs.

## Project structure

```
.
├── app.py                # Space entry point: FastAPI app + Gradio stub for ZeroGPU
├── data/
│   ├── cv.pdf            # CV, in the system prompt
│   ├── summary.txt       # summary, in the system prompt
│   └── knowledge/        # knowledge base: one Markdown file per topic (see its README)
├── src/ai_twin/
│   ├── api.py            # HTTP adapter: routes, Pydantic models, CORS, error handlers
│   ├── twin.py           # core logic and domain exceptions
│   ├── judge.py          # LLM-as-a-judge
│   ├── context.py        # the system prompt
│   ├── rag.py            # knowledge base: load, split, embed, index, search
│   ├── tools.py          # tool functions + JSON schemas, ntfy notifications
│   ├── config.py         # settings (env vars)
│   ├── __init__.py       # main(): runs the API locally
│   └── __main__.py       # enables `python -m ai_twin`
├── tests/                # pytest: RAG pipeline and agent loop, no network
├── Dockerfile            # portable alternative to the Space (unused by it)
├── requirements.txt      # exported from uv.lock, installed by the Space
├── .env.example
└── pyproject.toml
```

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/), an OpenAI API key, and optionally an Anthropic key for the judge.

```bash
cd AI-Twin
uv sync
cp .env.example .env      # then set the keys
uv run uvicorn ai_twin.api:app --reload --port 8000
```

The first start downloads the embedding model (about 90 MB, into fastembed's cache); after that, `HF_HUB_OFFLINE=1` skips the online check.

Open http://localhost:8000/docs. To try the chat UI, serve the portfolio on port 5500 from the repository root (this origin is allowed by `.env.example`):

```bash
uv run --project AI-Twin python -m http.server 5500 --bind 127.0.0.1
```

To run exactly what the Space runs (API + Gradio stub, on port 7860): `uv run python app.py`.

Run the tests with `uv run pytest`.

After changing dependencies, regenerate `requirements.txt` (without the local package, which the Space cannot install):

```bash
uv export --format requirements-txt --no-hashes --no-dev --no-emit-project -o requirements.txt
```

## Configuration

| Variable            | Default                     | Description                                  |
|---------------------|-----------------------------|----------------------------------------------|
| `OPENAI_API_KEY`    | (required)                  | OpenAI API key                               |
| `ANTHROPIC_API_KEY` | (none: judge disabled)      | Anthropic API key for the judge              |
| `MODEL_NAME`        | `gpt-5.4-nano`              | Chat model                                   |
| `REASONING_EFFORT`  | `none`                      | Chat model reasoning effort (`none` is the only value `gpt-5.4-nano` accepts with tools in Chat Completions) |
| `JUDGE_ENABLED`     | `true`                      | Turn the judge on or off                     |
| `JUDGE_MODEL`       | `claude-haiku-5-5`          | Judge model                                  |
| `ALLOWED_ORIGINS`   | `https://marczhg.github.io` | Comma-separated origins allowed by CORS      |
| `NTFY_TOPIC`        | (none)                      | ntfy.sh topic for notifications              |
| `DATA_DIR`          | `data/`                     | Folder containing `cv.pdf`, `summary.txt` and `knowledge/` |
| `EMBEDDING_MODEL`   | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model (any model fastembed supports) |
| `CHUNK_SIZE`        | `800`                       | Maximum chunk length, in characters          |
| `CHUNK_OVERLAP`     | `100`                       | Overlap between consecutive chunks           |
| `RAG_TOP_K`         | `5`                         | Passages returned per search                 |

## Deployment

Pushing changes under `AI-Twin/` to `main` triggers `.github/workflows/deploy-ai-twin.yml`, which uploads this folder to the Space and deletes Python files that no longer exist locally. The Space installs `requirements.txt` and runs `app.py`. Secrets (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `NTFY_TOPIC`) are set in the Space settings.

## Tech stack

Python · FastAPI · Pydantic · OpenAI API (tool calling) · Anthropic API (judge) · pypdf · LangChain · Chroma · fastembed (ONNX Runtime) · uv · Hugging Face Spaces · GitHub Actions
