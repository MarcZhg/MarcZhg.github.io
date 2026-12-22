import json
from types import SimpleNamespace

import pytest

from ai_twin.judge import Evaluation
from ai_twin.rag import build_vector_store, load_knowledge, split_documents
from ai_twin.tools import handle_tool_calls
from ai_twin.twin import Twin
from conftest import KeywordEmbeddings


def tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def completion(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    finish_reason = "tool_calls" if tool_calls else "stop"
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=message)])


class FakeOpenAI:
    """Replays scripted completions and records what the twin sent."""

    def __init__(self, *completions):
        self._completions = list(completions)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        return self._completions.pop(0)


class RecordingJudge:
    def __init__(self):
        self.calls = []

    def evaluate(self, message, history, answer, tools_called, retrieved=None):
        self.calls.append({"tools_called": tools_called, "retrieved": retrieved})
        return Evaluation(is_acceptable=True, feedback="ok")


@pytest.fixture
def store(knowledge):
    return build_vector_store(split_documents(load_knowledge(knowledge)), KeywordEmbeddings())


def test_handle_tool_calls_runs_extra_tools():
    results = handle_tool_calls(
        [tool_call("search_knowledge", {"query": "pytorch"})],
        {"search_knowledge": lambda query: f"found {query}"},
    )
    assert results == [{"role": "tool", "content": json.dumps("found pytorch"), "tool_call_id": "call_1"}]


def test_handle_tool_calls_survives_a_failing_tool():
    def broken(query):
        raise RuntimeError("index down")

    results = handle_tool_calls([tool_call("search_knowledge", {"query": "x"})], {"search_knowledge": broken})

    assert json.loads(results[0]["content"]) == "Tool search_knowledge failed"


def test_twin_offers_search_knowledge(store):
    client = FakeOpenAI(completion("Hello!"))

    Twin(client, "system", store).respond("hi", [], "1.2.3.4")

    tool_names = [tool["function"]["name"] for tool in client.requests[0]["tools"]]
    assert "search_knowledge" in tool_names


def test_twin_searches_and_gives_the_passages_to_the_judge(store):
    client = FakeOpenAI(
        completion(tool_calls=[tool_call("search_knowledge", {"query": "classifier pytorch"})]),
        completion("I trained it with PyTorch."),
    )
    judge = RecordingJudge()

    answer = Twin(client, "system", store, judge).respond("Which framework?", [], "1.2.3.4")

    assert answer == "I trained it with PyTorch."
    tool_message = client.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert "20-experience/buyco/classifier.md" in json.loads(tool_message["content"])
    assert judge.calls[0]["tools_called"] == ["search_knowledge"]
    assert "PyTorch" in judge.calls[0]["retrieved"][0]
