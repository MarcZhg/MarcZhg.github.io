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

A chatbot that acts as my **digital twin**: visitors to my portfolio ask it about my background, skills and projects, and it answers in my name, using my CV and a short personal summary as its only source of truth.

This folder is the **backend**: a FastAPI service hosted on a Hugging Face Space. The chat interface lives in the portfolio itself (`chat.js`, `chat.css` at the repository root): a floating widget on the home page and a full-page chat on `twin.html`.

## Features

- **Grounded answers**: the system prompt is built from `data/cv.pdf` (parsed with `pypdf`) and `data/summary.txt`; the model is told never to make up an answer.
- **Tool calling** (OpenAI Chat Completions):
  - `record_user_details`: notifies me when a visitor leaves an email to get in touch.
  - `record_unknown_question`: notifies me of every question the twin could not answer, so I can improve its context.
- **LLM as a judge**: a second model, from another provider (Anthropic), reviews each reply; a rejected reply is regenerated once with the judge's feedback.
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
2. **`twin.py`** applies the per-IP rate limit, keeps the last 20 history messages, and runs the agent loop: call the model, execute tool calls, call again (at most 5 rounds).
3. **`judge.py`** reviews the answer. If it is rejected, the twin answers again once, with the judge's feedback in its prompt; if that fails too, it declines politely.
4. Failures are raised as domain exceptions (`RateLimited`, `Unavailable`...) and translated into HTTP codes by `api.py`.

## Design decisions

These are the choices I made and why, including the trade-offs I accepted.

### A framework-agnostic core, thin adapters
`twin.py` holds all the logic and knows nothing about HTTP: it takes plain Python values and raises domain exceptions. The web layer (`api.py`) only translates: JSON to Python, exceptions to status codes. This is a light version of the *ports and adapters* (hexagonal) architecture.

It paid off during the migration from Gradio to FastAPI: I first extracted the core behind the existing Gradio UI (behavior unchanged), then added the FastAPI adapter next to it, and both ran side by side until the switch. No business logic was rewritten.

### My own API and UI instead of an embedded Gradio app
The first version was a Gradio app embedded in the portfolio through an iframe. It worked, but the chat looked foreign to the site and I had no control over the UX. Exposing a small JSON API lets the portfolio own the interface (a widget in the site's design system, a full-page view, conversation kept across pages), and the same endpoint could serve other clients later.

### No RAG: the whole context fits in the prompt
The knowledge base is one CV and one summary. Retrieval would add an embedding store and a failure mode (missing the right chunk) without improving answers; putting everything in the system prompt lets the model see all the facts every time. RAG becomes worth it if the corpus grows to many documents.

### Never trust the client
With Gradio, the conversation history was managed server-side. Now the browser sends it, so anyone can forge it, for example injecting a fake `system` message. The API rejects any role other than `user` / `assistant`, caps message and history sizes, and the core re-checks its own limits (defense in depth). On the front end, model output is HTML-escaped before a minimal markdown renderer runs, and only `http(s)` / `mailto` links are allowed, to prevent XSS.

CORS is configured with an explicit origin list, but it is not treated as security: it only stops other websites from using the bot from their visitors' browsers. Scripts ignore it; validation and rate limiting are what protect the API.

### Errors are typed, details stay on the server
Error responses share FastAPI's `{"detail": ...}` format with the right status code (422, 429 with `Retry-After`, 503), so the front end picks the message to display from the code. The underlying cause (an OpenAI authentication error, for example) is chained with `raise ... from` and logged, never sent to the client.

### Synchronous endpoints on purpose
The OpenAI and Anthropic SDK calls are blocking. Routes are plain `def`, so FastAPI runs them in a thread pool; with `async def` a single slow model call would freeze the event loop for every visitor, health checks included.

### Hosting under a free-tier constraint
On a free Hugging Face account, Docker Spaces are no longer available: the only Spaces that run a server are Gradio Spaces on ZeroGPU, and ZeroGPU only starts if a `@spaces.GPU` function is wired to a Gradio event. Rather than pay for a plan or move to another host, `app.py` mounts a minimal Gradio page containing that (never called) stub inside the FastAPI app and serves everything with uvicorn. The Space is a Gradio Space in name only.

One pitfall surfaced only in production: Spaces enable Gradio's server-side rendering, whose Node server grabs the first free port from 7860 while the page is mounted, before uvicorn binds it. It went unnoticed locally because Windows lets `0.0.0.0:7860` and `127.0.0.1:7860` coexist, whereas Linux refuses the second bind. The stub is mounted with `ssr_mode=False`.

The cost is a heavy dependency (Gradio) used only to boot, and reliance on platform behavior that may change. The core and the API do not depend on it: the `Dockerfile` runs the same API on any container host, as an escape hatch.

### Known limitations and next steps
- **Rate limiting is in memory**: it resets when the Space restarts and would not be shared across several processes. A shared store (Redis) would fix both if traffic required it.
- **The client IP comes from `X-Forwarded-For`**, whose first value can be forged by the client to bypass the rate limit. The fix is to trust only the entry added by the platform's proxy.
- **No streaming**: the judge needs the complete answer before it can approve it, so answers arrive in one piece. Streaming would mean judging after the fact or dropping the judge for some replies.
- **Cold starts**: a free Space sleeps when idle. The front end calls `/health` as soon as a visitor shows interest (hovering the widget) to boot it early, and shows a "waking up" status.
- **Tests**: the behavior was checked manually and with throwaway scripts; the next step is a pytest suite using FastAPI's `TestClient` with a fake `Twin`.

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
│   ├── cv.pdf            # CV used as context
│   └── summary.txt       # short personal summary
├── src/ai_twin/
│   ├── api.py            # HTTP adapter: routes, Pydantic models, CORS, error handlers
│   ├── twin.py           # core logic and domain exceptions
│   ├── judge.py          # LLM-as-a-judge
│   ├── context.py        # builds the system prompt
│   ├── tools.py          # tool functions + JSON schemas, ntfy notifications
│   ├── config.py         # settings (env vars)
│   ├── __init__.py       # main(): runs the API locally
│   └── __main__.py       # enables `python -m ai_twin`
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

Open http://localhost:8000/docs. To try the chat UI, serve the portfolio on port 5500 from the repository root (this origin is allowed by `.env.example`):

```bash
uv run --project AI-Twin python -m http.server 5500 --bind 127.0.0.1
```

To run exactly what the Space runs (API + Gradio stub, on port 7860): `uv run python app.py`.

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
| `JUDGE_ENABLED`     | `true`                      | Turn the judge on or off                     |
| `JUDGE_MODEL`       | `claude-haiku-5-5`          | Judge model                                  |
| `ALLOWED_ORIGINS`   | `https://marczhg.github.io` | Comma-separated origins allowed by CORS      |
| `NTFY_TOPIC`        | (none)                      | ntfy.sh topic for notifications              |
| `DATA_DIR`          | `data/`                     | Folder containing `cv.pdf` and `summary.txt` |

## Deployment

Pushing changes under `AI-Twin/` to `main` triggers `.github/workflows/deploy-ai-twin.yml`, which uploads this folder to the Space and deletes Python files that no longer exist locally. The Space installs `requirements.txt` and runs `app.py`. Secrets (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `NTFY_TOPIC`) are set in the Space settings.

## Tech stack

Python · FastAPI · Pydantic · OpenAI API (tool calling) · Anthropic API (judge) · pypdf · uv · Hugging Face Spaces · GitHub Actions
