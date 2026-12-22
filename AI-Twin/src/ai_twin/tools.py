import json
import httpx
from ai_twin.config import NTFY_TOPIC


def notify(title, message):
    print(f"[{title}] {message}", flush=True)
    if not NTFY_TOPIC:
        return
    try:
        httpx.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            content=message.encode("utf-8"),
            headers={"Title": title},
            timeout=5,
        )
    except httpx.HTTPError as e:
        print(f"ntfy failed: {e}", flush=True)


def record_user_details(email, name="Name not provided", notes="Notes not provided"):
    notify("AI Twin - new contact", f"{name} <{email}>\n{notes}")
    return "User details received"


def record_unknown_question(question):
    notify("AI Twin - unknown question", question)
    return "Unknown question received"


record_user_details_json = {
    "name": "record_user_details",
    "description": "Record a visitor who wants to get in touch. Call this as soon as the visitor has given an email address.",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "The email address of the user"},
            "name": {"type": "string", "description": "The user's name, if they provided it"},
            "notes": {"type": "string", "description": "Any additional info about the conversation that's worth recording to give context"}
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Record a question about me that neither my summary and CV nor search_knowledge could answer. Call it BEFORE replying that you don't know. Also call it for personal questions not covered by the knowledge base (opinions, family, etc.).",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The visitor's question, verbatim"}
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

search_knowledge_json = {
    "name": "search_knowledge",
    "description": "Search my knowledge base (education, experience, projects, skills, involvement, interests, languages, career goals, recruiter FAQ). Use it when the visitor asks for details that my summary and CV in your instructions don't cover. Write specific queries.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "A self-contained search query in English, e.g. 'document classifier BuyCo model evaluation'. Resolve references to earlier messages ('that project') into names."}
        },
        "required": ["query"],
        "additionalProperties": False
    }
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json},
    {"type": "function", "function": search_knowledge_json},
]

tool_map = {
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question
}


def handle_tool_calls(tool_calls, extra_tools: dict | None = None):
    available = {**tool_map, **(extra_tools or {})}
    results = []
    for tool_call in tool_calls:
        tool_name = tool_call.function.name
        print(f"Tool called: {tool_name}", flush=True)
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            arguments = None
        tool = available.get(tool_name)
        if tool and isinstance(arguments, dict):
            try:
                result = tool(**arguments)
            except Exception as e:
                print(f"Tool {tool_name} failed: {e!r}", flush=True)
                result = f"Tool {tool_name} failed"
        else:
            result = f"Invalid tool call: {tool_name}"
        results.append({
            "role": "tool",
            "content": json.dumps(result),
            "tool_call_id": tool_call.id
        })
    return results