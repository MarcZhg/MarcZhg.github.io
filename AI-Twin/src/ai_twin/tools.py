import json
import httpx
from ai_twin.config import NTFY_TOPIC


def _notify(title, message):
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
    _notify("AI Twin - new contact", f"{name} <{email}>\n{notes}")
    return "User details received"


def record_unknown_question(question):
    _notify("AI Twin - unknown question", question)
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
    "description": "Record a question whose answer is NOT explicitly stated in the provided summary or CV. Call this BEFORE replying whenever you cannot answer from the provided information, including personal questions (opinions, family, etc.) and any fact not written in the context.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The visitor's question, verbatim"}
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json}
]

tool_map = {
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question
}


def handle_tool_calls(tool_calls):
    results = []
    for tool_call in tool_calls:
        tool_name = tool_call.function.name
        print(f"Tool called: {tool_name}", flush=True)
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            arguments = None
        tool = tool_map.get(tool_name)
        if tool and arguments is not None:
            result = tool(**arguments)
        else:
            result = f"Invalid tool call: {tool_name}"
        results.append({
            "role": "tool",
            "content": json.dumps(result),
            "tool_call_id": tool_call.id
        })
    return results
