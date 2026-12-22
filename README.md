# Marc Zhang: portfolio

Personal portfolio, served by GitHub Pages at https://marczhg.github.io, with an AI twin that answers visitors' questions about my background.

## Structure

```
.
├── index.html      # home page, with the floating AI twin widget
├── twin.html       # full-page chat with the AI twin
├── styles.css      # site design system (zinc palette, Geist)
├── chat.css        # chat component (widget + full page), built on the same tokens
├── script.js       # site behavior (navigation, reveal on scroll)
├── chat.js         # chat client: calls the AI twin API
├── .nojekyll       # tells GitHub Pages to serve files as-is (no Jekyll)
├── .github/workflows/deploy-ai-twin.yml   # deploys AI-Twin/ to Hugging Face
└── AI-Twin/        # the AI twin backend (FastAPI), see AI-Twin/README.md
```

## Website

Plain HTML, CSS and JavaScript: no framework, no build step. Pushing to `main` publishes the site.

The chat UI is one component used in two places: a floating widget that opens a phone-sized panel on the home page, and a larger chat on `twin.html`. The conversation is kept in `sessionStorage`, so it follows the visitor from the widget to the full page. `chat.js` calls `http://localhost:8000` when the site runs locally and the Hugging Face Space otherwise.

## AI Twin

The backend lives in [`AI-Twin/`](AI-Twin/README.md): a FastAPI service (OpenAI tool calling, RAG with Chroma, an Anthropic judge, Pydantic validation, rate limiting) hosted on a Hugging Face Space. Pushing changes under `AI-Twin/` to `main` redeploys it through GitHub Actions.

Its README explains the architecture and the design decisions: the framework-agnostic core, the RAG over a Markdown knowledge base, the security choices, and how the API runs on a free Space.

## Run everything locally

```bash
# Terminal 1: the API (needs AI-Twin/.env, see AI-Twin/.env.example)
cd AI-Twin
uv sync
uv run uvicorn ai_twin.api:app --reload --port 8000

# Terminal 2: the website, from the repository root
uv run --project AI-Twin python -m http.server 5500 --bind 127.0.0.1
```

Then open http://127.0.0.1:5500. Serve the site on port 5500: it is the origin the local API allows (CORS), and opening `index.html` as a file will not work.
