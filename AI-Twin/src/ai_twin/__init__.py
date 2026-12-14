"""AI Twin: a chatbot that answers visitors' questions about my career, as my digital twin."""

def main() -> None:
    """Run the API locally: `uv run ai-twin` (HOST and PORT can be overridden)."""
    import os

    import uvicorn

    uvicorn.run(
        "ai_twin.api:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
