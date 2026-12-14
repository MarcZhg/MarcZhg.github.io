import gradio as gr
from openai import OpenAI

from ai_twin.context import build_system_prompt
from ai_twin.judge import create_judge
from ai_twin.styles import CSS, EXAMPLES, JS
from ai_twin.twin import Twin, MessageTooLong, RateLimited, Unavailable


RATE_LIMITED_MESSAGE = "You've sent a lot of messages! Please come back later, or use the contact section of the website."
UNAVAILABLE_MESSAGE = "I'm unavailable right now. Please use the contact section of the website."


try:
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn


def _client_ip(request: gr.Request | None) -> str:
    if request is None:
        return "unknown"
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


@gpu
def _zerogpu_stub():
    """Never called. ZeroGPU Spaces refuse to start without one @spaces.GPU
    function wired to an event; the twin needs no GPU (OpenAI does the work)."""
    return None


def launch() -> None:
    twin = Twin(OpenAI(), build_system_prompt(), create_judge())

    def chat(message, history, request: gr.Request):
        try:
            return twin.respond(message, history, _client_ip(request))
        except MessageTooLong as e:
            return f"Please keep your message under {e.max_chars} characters."
        except RateLimited:
            return RATE_LIMITED_MESSAGE
        except Unavailable as e:
            print(f"Twin unavailable: {e!r} (cause: {e.__cause__!r})", flush=True)
            return UNAVAILABLE_MESSAGE

    with gr.Blocks(title="Digital Twin") as demo:
        gr.ChatInterface(
            chat,
            examples=EXAMPLES,
            title="Digital Twin",
            description="Talk to my AI twin about my career",
            chatbot=gr.Chatbot(show_label=False),
            concurrency_limit=10,
        )
        gr.Button(visible=False).click(_zerogpu_stub)
    demo.launch(css=CSS, js=JS, theme=gr.themes.Base())
