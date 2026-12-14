from typing import Literal
from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field
from ai_twin.twin import MAX_MESSAGE_CHARS, Twin
from ai_twin.context import build_system_prompt
from ai_twin.judge import create_judge


MAX_CONTENT_LENGTH = 4000
MAX_HISTORY_LENGTH = 50


class StrictModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class ChatMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_CONTENT_LENGTH)


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_LENGTH)


class ChatResponse(BaseModel):
    answer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.twin = Twin(OpenAI(), build_system_prompt(), create_judge())
    print("Twin created")
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


@app.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    request: Request
):
    twin: Twin = request.app.state.twin
    history = [message.model_dump() for message in body.history]
    answer = twin.respond(body.message, history, _client_ip(request))
    return ChatResponse(answer=answer)