import time
from collections import defaultdict, deque

from langchain_chroma import Chroma
from openai import OpenAI

from ai_twin.config import MODEL_NAME, REASONING_EFFORT
from ai_twin.judge import Judge
from ai_twin.rag import format_results, search
from ai_twin.tools import handle_tool_calls, notify, tools


MAX_TOOL_ROUNDS = 5
MAX_MESSAGE_CHARS = 1000
MAX_HISTORY_MESSAGE = 20
MAX_OUTPUT_TOKENS = 800
RATE_LIMIT = 30
RATE_WINDOW = 3600


REJECTED_MESSAGE = (
    "I'd rather keep this conversation focused on my professional background. "
    "Feel free to ask me about my experience, skills or projects!"
)


def _rejected_prompt(system_prompt: str, answer: str, feedback: str, tools_called: list[str],
                     retrieved: list[str]) -> str:
    already = ", ".join(tools_called) if tools_called else "none"
    passages = (
        "\n\n## Knowledge base passages already found for this message\n\n" + "\n\n---\n\n".join(retrieved)
        if retrieved else ""
    )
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
        f"{passages}"
    )


class TwinError(Exception):
    """Base class for every failure the twin reports to its callers."""


class MessageTooLong(TwinError):
    def __init__(self, max_chars: int):
        super().__init__(f"Message longer than {max_chars} characters")
        self.max_chars = max_chars


class RateLimited(TwinError):
    """The visitor sent too many messages in the current window."""


class Unavailable(TwinError):
    """The language model could not be reached or returned nothing."""


class Twin:
    def __init__(self, client: OpenAI, system_prompt: str, knowledge: Chroma, judge: Judge | None = None):
        self.client = client
        self.system_prompt = system_prompt
        self.knowledge = knowledge
        self.judge = judge
        self._hits: dict[str, deque] = defaultdict(deque)

    def _complete(self, messages):
        return self.client.chat.completions.create(
            model=MODEL_NAME, messages=messages, tools=tools,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            reasoning_effort=REASONING_EFFORT,
        )

    def _search_tool(self, retrieved: list[str]):
        """search_knowledge for one reply. What it finds is kept in `retrieved`, for the judge.

        A new list per reply, never an attribute: requests run in parallel threads.
        """
        def search_knowledge(query: str) -> str:
            print(f"search_knowledge: {query!r}", flush=True)
            found = format_results(search(self.knowledge, query))
            retrieved.append(found)
            return found
        return search_knowledge

    def _run_agent(self, system: str, history: list[dict], message: str) -> tuple[str | None, list[str], list[str]]:
        """Returns the answer, the names of the tools called and the passages search_knowledge found."""
        messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": message}]
        tools_called: list[str] = []
        retrieved: list[str] = []
        extra_tools = {"search_knowledge": self._search_tool(retrieved)}
        response = self._complete(messages)
        rounds = 0
        while response.choices[0].finish_reason == "tool_calls" and rounds < MAX_TOOL_ROUNDS:
            assistant_message = response.choices[0].message
            messages.append(assistant_message)
            tools_called += [tool_call.function.name for tool_call in assistant_message.tool_calls]
            messages.extend(handle_tool_calls(assistant_message.tool_calls, extra_tools))
            response = self._complete(messages)
            rounds += 1
        return response.choices[0].message.content, tools_called, retrieved

    def _is_rate_limited(self, ip: str) -> bool:
        now = time.time()
        hits = self._hits[ip]
        while hits and now - hits[0] > RATE_WINDOW:
            hits.popleft()
        if len(hits) >= RATE_LIMIT:
            return True
        hits.append(now)
        return False

    def respond(self, message: str, history: list[dict], client_ip: str) -> str:
        if len(message) > MAX_MESSAGE_CHARS:
            raise MessageTooLong(MAX_MESSAGE_CHARS)
        if self._is_rate_limited(client_ip):
            raise RateLimited()

        history = [
            {"role": h["role"], "content": h["content"]}
            for h in history[-MAX_HISTORY_MESSAGE:]
            if h["role"] in ("user", "assistant")
        ]

        try:
            answer, tools_called, retrieved = self._run_agent(self.system_prompt, history, message)
        except Exception as e:
            raise Unavailable("OpenAI call failed") from e

        if not answer:
            raise Unavailable("OpenAI returned an empty answer")
        if self.judge is None:
            return answer

        evaluation = self.judge.evaluate(message, history, answer, tools_called, retrieved)
        if evaluation is None or evaluation.is_acceptable:
            return answer

        notify(
            "AI Twin - judge rejection",
            f"Question: {message}\n\nRejected reply: {answer}\n\nFeedback: {evaluation.feedback}",
        )
        retry_system = _rejected_prompt(self.system_prompt, answer, evaluation.feedback, tools_called, retrieved)
        try:
            retry_answer, _, _ = self._run_agent(retry_system, history, message)
        except Exception as e:
            print(f"OpenAI error on retry: {e}", flush=True)
            return REJECTED_MESSAGE
        return retry_answer or REJECTED_MESSAGE
