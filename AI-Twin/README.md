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
short_description: Chat with Marc's AI digital twin
---

# AI Twin

A chatbot that acts as my **digital twin**: visitors to my portfolio can ask it about my background, skills and experience, and it answers in my name, using my CV and a short personal summary as its only source of truth.

<!-- Add a screenshot: ![Screenshot](docs/screenshot.png) -->

## Features

- **Grounded answers**: the system prompt is built from `data/cv.pdf` (parsed with `pypdf`) and `data/summary.txt`. The model is told never to make up an answer.
- **Tool calling** (OpenAI Chat Completions):
  - `record_user_details`: saves the email of a visitor who wants to get in touch.
  - `record_unknown_question`: logs every question the twin could not answer, so I can improve its context.
- **Custom Gradio UI**: dark/light theme, example prompts, auto-focus on the input.

## How it works

```
visitor message
      │
      ▼
 Gradio ChatInterface ──► OpenAI model (system prompt = summary + CV)
                               │
                 finish_reason == "tool_calls" ?
                     │ yes                    │ no
                     ▼                        ▼
           run the tools locally         final answer
           (write to output/)            shown to the visitor
           and send the results
           back to the model
```

## Project structure

```
.
├── data/
│   ├── cv.pdf            # CV used as context
│   └── summary.txt       # short personal summary
├── src/ai_twin/
│   ├── __init__.py       # entry point: main()
│   ├── __main__.py       # enables `python -m ai_twin`
│   ├── app.py            # Gradio UI + tool-calling loop
│   ├── config.py         # paths and settings (env vars)
│   ├── context.py        # builds the system prompt
│   ├── styles.py         # CSS / JS / example prompts
│   └── tools.py          # tool functions + JSON schemas
├── .env.example
└── pyproject.toml
```

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
git clone <repo-url>
cd AI-Twin
uv sync
cp .env.example .env      # then set OPENAI_API_KEY
uv run ai-twin
```

The app opens at http://127.0.0.1:7860.

## Configuration

| Variable         | Default        | Description                                  |
|------------------|----------------|----------------------------------------------|
| `OPENAI_API_KEY` | (required)     | OpenAI API key                               |
| `MODEL_NAME`     | `gpt-5.4-mini` | Chat model to use                            |
| `DATA_DIR`       | `data/`        | Folder containing `cv.pdf` and `summary.txt` |
| `OUTPUT_DIR`     | `output/`      | Where tool calls are logged (git-ignored)    |

## Make it your own

Replace `data/cv.pdf` and `data/summary.txt` with your own, then run the app.

## Tech stack

Python · OpenAI API (tool calling) · Gradio · pypdf · uv
