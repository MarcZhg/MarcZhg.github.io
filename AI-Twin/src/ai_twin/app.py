import gradio as gr
import time
from openai import OpenAI
from collections import defaultdict, deque
from ai_twin.config import MODEL_NAME
from ai_twin.context import build_system_prompt
from ai_twin.judge import Judge, create_judge
from ai_twin.styles import CSS, EXAMPLES, JS
from ai_twin.tools import handle_tool_calls, notify, tools


MAX_TOOL_ROUNDS = 5
MAX_MESSAGE_CHARS = 1000
MAX_HISTORY_MESSAGE = 20
MAX_OUTPUT_TOKENS = 800
RATE_LIMIT = 30
RATE_WINDOW = 3600


UNAVAILABLE_MESSAGE = "I'm unavailable right now. Please use the contact section of the website."
EMPTY_MESSAGE = "Sorry, something went wrong. Please try again."
REJECTED_MESSAGE = (
    "I'd rather keep this conversation focused on my professional background. "
    "Feel free to ask me about my experience, skills or projects!"
)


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


def _rejected_prompt(system_prompt: str, answer: str, feedback: str, tools_called: list[str]) -> str:
    already = ", ".join(tools_called) if tools_called else "none"
    return (
        f"{system_prompt}\n\n"
        "# Previous answer rejected\n\n"
        "You just tried to reply, but quality control rejected your reply. "
        "Write a new reply that fixes the problem, following the rules above. "
        "If the request is off-topic, decline it in one natural sentence and do not reframe it through your job.\n\n"
        f"## Your attempted answer\n\n{answer}\n\n"
        f"## Reason for rejection\n\n{feedback}\n\n"
        f"## Tools already called for this message\n\n{already}\n"
        "Do not call these tools again with the same arguments."     
    )


def create_chat(client: OpenAI, system_prompt: str, judge: Judge | None = None):

    def complete(messages):
        return client.chat.completions.create(
            model=MODEL_NAME, messages=messages, tools=tools,
            max_completion_tokens=MAX_OUTPUT_TOKENS
        )

    def run_agent(system: str, history: list[dict], message: str) -> tuple[str | None, list[str]]:
        messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": message}]
        tools_called: list[str] = []
        response = complete(messages)
        rounds = 0
        while response.choices[0].finish_reason == "tool_calls" and rounds < MAX_TOOL_ROUNDS:
            assistant_message = response.choices[0].message
            messages.append(assistant_message)
            tools_called += [tool_call.function.name for tool_call in assistant_message.tool_calls]
            messages.extend(handle_tool_calls(assistant_message.tool_calls))
            response = complete(messages)
            rounds += 1
        return response.choices[0].message.content, tools_called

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

        try:
            answer, tools_called = run_agent(system_prompt, history, message)
        except Exception as e:
            print(f"OpenAI error: {e}", flush=True)
            return UNAVAILABLE_MESSAGE

        if not answer:
            return EMPTY_MESSAGE
        if judge is None:
            return answer

        evaluation = judge.evaluate(message, history, answer, tools_called)
        if evaluation is None or evaluation.is_acceptable:
            return answer

        notify(
            "AI Twin - judge rejection",
            f"Question: {message}\n\nRejected reply: {answer}\n\nFeedback: {evaluation.feedback}",
        )
        retry_system = _rejected_prompt(system_prompt, answer, evaluation.feedback, tools_called)
        try:
            retry_answer, _ = run_agent(retry_system, history, message)
        except Exception as e:
            print(f"OpenAI error on retry: {e}", flush=True)
            return REJECTED_MESSAGE
        return retry_answer or REJECTED_MESSAGE

    return chat


@gpu
def _zerogpu_stub():
    """Never called. ZeroGPU Spaces refuse to start without one @spaces.GPU
    function wired to an event; the twin needs no GPU (OpenAI does the work)."""
    return None


def launch() -> None:
    chat = create_chat(OpenAI(), build_system_prompt(), create_judge())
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
