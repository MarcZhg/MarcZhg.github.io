from typing import Literal
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field
from ai_twin.twin import MAX_MESSAGE_CHARS, RATE_WINDOW, Twin, MessageTooLong, RateLimited, Unavailable
from ai_twin.context import build_system_prompt
from ai_twin.judge import create_judge
from ai_twin.config import ALLOWED_ORIGINS
from ai_twin.rag import build_index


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
    # Rebuilt in memory at every start, from data/knowledge/. It only adds detail to the CV
    # and summary in the prompt, but a failure here still stops the server.
    knowledge = build_index()
    print(f"Knowledge index built: {len(knowledge.get(include=[])['ids'])} chunks", flush=True)
    app.state.twin = Twin(OpenAI(), build_system_prompt(), knowledge, create_judge())
    print("Twin created")
    yield


app = FastAPI(lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


@app.exception_handler(MessageTooLong)
async def handle_message_too_long(request: Request, exc: MessageTooLong):
    return JSONResponse(
        status_code=422,
        content={"detail": f"Message must be at most {exc.max_chars} characters"}
    )


@app.exception_handler(RateLimited)
async def handle_rate_limited(request: Request, exc: RateLimited):
    return JSONResponse(
        status_code=429,
        content={"detail": "Too many messages. Try again later."},
        headers={"Retry-After": str(RATE_WINDOW)}
    )


@app.exception_handler(Unavailable)
async def handle_unavailable(request: Request, exc: Unavailable):
    print(f"Twin unavailable: {exc!r} (cause: {exc.__cause__!r})", flush=True)
    return JSONResponse(
        status_code=503,
        content={"detail": "The assistant is temporarily unavailable."}
    )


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