import gradio as gr
import time
from openai import OpenAI
from collections import defaultdict, deque
from ai_twin.config import MODEL_NAME
from ai_twin.context import build_system_prompt
from ai_twin.styles import CSS, EXAMPLES, JS
from ai_twin.tools import handle_tool_calls, tools


MAX_TOOL_ROUNDS = 5
MAX_MESSAGE_CHARS = 1000
MAX_HISTORY_MESSAGE = 20
MAX_OUTPUT_TOKENS = 800
RATE_LIMIT = 30
RATE_WINDOW = 3600


try:  
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn


_hits: dict[str, deque] = defaultdict(deque)


def _client_ip(request: gr.Request | None) -> str:
    if request is None:
        return "unknown"
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _is_rate_limited(ip):
    now = time.time()
    hits = _hits[ip]
    while hits and now - hits[0] > RATE_WINDOW:
        hits.popleft()
    if len(hits) >= RATE_LIMIT:
        return True
    hits.append(now)
    return False


def create_chat(client: OpenAI, system_prompt: str):
    system = [{"role": "system", "content": system_prompt}]

    def complete(messages):
        return client.chat.completions.create(
            model=MODEL_NAME, messages=messages, tools=tools,
            max_completion_tokens=MAX_OUTPUT_TOKENS
        )

    def chat(message, history, request: gr.Request):
        if len(message) > MAX_MESSAGE_CHARS:
            return f"Please keep your message under {MAX_MESSAGE_CHARS} characters."
        if _is_rate_limited(_client_ip(request)):
            return "You've sent a lot of messages! Please come back later, or use the contact section of the website."

        history = [
            {"role": h["role"], "content": h["content"]}
            for h in history[-MAX_HISTORY_MESSAGE:]
            if h["role"] in ("user", "assistant")
        ]
        messages = system + history + [{"role": "user", "content": message}]

        try:
            response = complete(messages)
            rounds = 0
            while response.choices[0].finish_reason == "tool_calls" and rounds < MAX_TOOL_ROUNDS:
                assistant_message = response.choices[0].message
                messages.append(assistant_message)
                messages.extend(handle_tool_calls(assistant_message.tool_calls))
                response = complete(messages)
                rounds += 1
        except Exception as e:
            print(f"OpenAI error: {e}", flush=True)
            return "I'm unavailable right now. Please use the contact section of the website."

        return response.choices[0].message.content or "Sorry, something went wrong. Please try again."

    return chat


@gpu
def _zerogpu_stub():
    """Never called. ZeroGPU Spaces refuse to start without one @spaces.GPU
    function wired to an event; the twin needs no GPU (OpenAI does the work)."""
    return None


def launch() -> None:
    chat = create_chat(OpenAI(), build_system_prompt())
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
