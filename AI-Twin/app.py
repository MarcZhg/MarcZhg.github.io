"""Entry point of the Hugging Face Space.

The real application is the FastAPI app in src/ai_twin/api.py. This file only
exists because of a hosting constraint: on a free Hugging Face account, the only
Spaces that can run a server are Gradio Spaces on ZeroGPU hardware, and ZeroGPU
refuses to start without a @spaces.GPU function wired to a Gradio event.

So the Space is a Gradio Space in name only: it mounts a tiny Gradio page (the
GPU stub) inside the FastAPI app, then serves the whole thing with uvicorn.
Locally, run the API directly instead: `uv run uvicorn ai_twin.api:app --reload`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

try:  # only installed on ZeroGPU Spaces
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn

import gradio as gr
import uvicorn
from fastapi.responses import RedirectResponse

from ai_twin.api import app

SITE_URL = "https://marczhg.github.io"
GRADIO_PATH = "/gradio"


@gpu
def _zerogpu_stub():
    """Never called. ZeroGPU needs one @spaces.GPU function wired to an event;
    the twin needs no GPU (OpenAI and Anthropic do the work)."""
    return None


with gr.Blocks(title="AI Twin API") as stub_page:
    gr.Markdown(
        "This Space hosts the API behind Marc's AI twin. "
        f"Chat with it on [{SITE_URL.removeprefix('https://')}]({SITE_URL})."
    )
    gr.Button(visible=False).click(_zerogpu_stub)


@app.get("/", include_in_schema=False)
def root():
    # The Space page loads "/": show the stub page instead of a 404.
    return RedirectResponse(GRADIO_PATH)


# ssr_mode=False: Spaces turn Gradio's server-side rendering on, which starts a
# Node server on the first free port from 7860, so it would take the port before
# uvicorn binds it. The stub page needs no SSR.
app = gr.mount_gradio_app(app, stub_page, path=GRADIO_PATH, ssr_mode=False)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
