from __future__ import annotations

import asyncio
import json
import random
import string
import time
import uuid
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from sse_starlette.sse import EventSourceResponse

app = FastAPI(title="Nexus AI Mock API", version="1.0.0")

VALID_MODEL = "nexus-ultra-v1"
UNSUPPORTED_PARAMS = {"presence_penalty", "frequency_penalty"}

MOCK_RESPONSES = [
    "Hello! How can I help you today?",
    "Sure, I'd be happy to help with that.",
    "That's an interesting question. Let me think about it.",
    "Based on the information provided, here's what I can tell you.",
    "I understand your request. Here's my response.",
]


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ImageURL(BaseModel):
    url: str
    width: int | None = None
    height: int | None = None


class ContentPart(BaseModel):
    type: str
    text: str | None = None
    image_url: ImageURL | None = None


class Message(BaseModel):
    role: str
    content: str | list[ContentPart]


class ToolDef(BaseModel):
    name: str
    description: str | None = None
    type: str = "function"
    parameters: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    max_completion_tokens: int = 1024
    temperature: int = 70
    stop_sequences: list[str] | None = Field(default=None, max_length=4)
    num_completions: int = 1
    tools: list[ToolDef] | None = None
    output_mode: str | None = "text"
    output_schema: dict[str, Any] | None = None
    client_metadata: dict[str, Any] | None = None
    stream: bool = False

    model_config = {"extra": "allow"}

    @model_validator(mode="before")
    @classmethod
    def reject_unsupported(cls, values: dict[str, Any]) -> dict[str, Any]:
        for param in UNSUPPORTED_PARAMS:
            if param in values:
                raise ValueError(param)
        return values


class ToolInvocation(BaseModel):
    invocation_id: str
    name: str
    args: dict[str, Any]


class OutputBlock(BaseModel):
    content: str | None
    finish_reason: str
    tool_invocations: list[ToolInvocation] | None = None


class UsageBlock(BaseModel):
    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    id: str
    model: str
    output: OutputBlock
    usage: UsageBlock


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resp_id() -> str:
    return "nxresp-" + "".join(random.choices(string.ascii_lowercase + string.digits, k=8))


def _count_input_tokens(messages: list[Message]) -> int:
    total = 0
    for msg in messages:
        if isinstance(msg.content, str):
            total += max(1, len(msg.content.split()))
        elif isinstance(msg.content, list):
            for part in msg.content:
                if part.type == "text" and part.text:
                    total += max(1, len(part.text.split()))
                elif part.type == "image_url" and part.image_url:
                    w = part.image_url.width or 512
                    h = part.image_url.height or 512
                    total += int((w * h) / 750)
    return total


def _make_tool_response(tools: list[ToolDef], input_tokens: int) -> ChatResponse:
    tool = tools[0]
    mock_args: dict[str, Any] = {}
    if tool.parameters and "properties" in tool.parameters:
        for prop_name, prop_def in tool.parameters["properties"].items():
            prop_type = prop_def.get("type", "string")
            if prop_type == "string":
                mock_args[prop_name] = f"mock_{prop_name}"
            elif prop_type == "integer":
                mock_args[prop_name] = 42
            elif prop_type == "number":
                mock_args[prop_name] = 3.14
            elif prop_type == "boolean":
                mock_args[prop_name] = True
            else:
                mock_args[prop_name] = f"mock_{prop_name}"

    invocation = ToolInvocation(
        invocation_id="inv_" + "".join(random.choices(string.ascii_lowercase + string.digits, k=6)),
        name=tool.name,
        args=mock_args,
    )
    output_tokens = max(1, len(json.dumps(mock_args).split()))
    return ChatResponse(
        id=_resp_id(),
        model=VALID_MODEL,
        output=OutputBlock(content=None, finish_reason="tool_call", tool_invocations=[invocation]),
        usage=UsageBlock(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _make_text_response(text: str, input_tokens: int) -> ChatResponse:
    output_tokens = max(1, len(text.split()))
    return ChatResponse(
        id=_resp_id(),
        model=VALID_MODEL,
        output=OutputBlock(content=text, finish_reason="end_turn"),
        usage=UsageBlock(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _make_json_response(schema: dict[str, Any] | None, input_tokens: int) -> ChatResponse:
    if schema and "properties" in schema:
        obj: dict[str, Any] = {}
        for key, val in schema["properties"].items():
            prop_type = val.get("type", "string")
            if prop_type == "string":
                obj[key] = f"mock_{key}"
            elif prop_type == "integer":
                obj[key] = 42
            elif prop_type == "number":
                obj[key] = 3.14
            elif prop_type == "boolean":
                obj[key] = True
            elif prop_type == "array":
                obj[key] = []
            elif prop_type == "object":
                obj[key] = {}
            else:
                obj[key] = None
        content = json.dumps(obj)
    else:
        content = json.dumps({"result": "mock_response"})

    output_tokens = max(1, len(content.split()))
    return ChatResponse(
        id=_resp_id(),
        model=VALID_MODEL,
        output=OutputBlock(content=content, finish_reason="end_turn"),
        usage=UsageBlock(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _generate_mock_text(max_tokens: int) -> str:
    text = random.choice(MOCK_RESPONSES)
    words = text.split()
    return " ".join(words[:max_tokens])


def _is_litellm_legacy_custom_request(body: dict[str, Any]) -> bool:
    # LiteLLM `provider=custom` does not send chat-style `messages`.
    # It sends a legacy prompt contract:
    # {
    #   "model": "...",
    #   "params": {
    #     "prompt": ["..."],
    #     "max_tokens": ...,
    #     "temperature": ...,
    #     "top_p": ...,
    #     "top_k": ...
    #   }
    # }
    #
    # We support that shape here specifically so this fake provider can be used
    # to test LiteLLM's legacy custom adapter, without changing the rest of the
    # handler's native Nexus-style chat contract.
    return isinstance(body.get("params"), dict)


def _make_litellm_legacy_custom_response(body: dict[str, Any]) -> dict[str, Any]:
    # LiteLLM `provider=custom` expects a legacy response contract:
    # {
    #   "data": [
    #     {
    #       "prompt": "...",
    #       "output": ["generated text"],
    #       "params": {...}
    #     }
    #   ],
    #   "message": "ok"
    # }
    #
    # This is intentionally different from the native Nexus mock response
    # returned by the chat-model path below.
    params = body.get("params", {})
    prompt_list = params.get("prompt") or [""]
    prompt_text = prompt_list[0] if prompt_list else ""
    max_tokens = params.get("max_tokens") or 1024
    text = _generate_mock_text(max_tokens)
    return {
        "data": [
            {
                "prompt": prompt_text,
                "output": [text],
                "params": {
                    "max_tokens": params.get("max_tokens"),
                    "temperature": params.get("temperature"),
                    "top_p": params.get("top_p"),
                    "top_k": params.get("top_k"),
                },
            }
        ],
        "message": "ok",
    }


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

def _validate_auth(nexus_key: str | None) -> None:
    if not nexus_key or nexus_key != "test-nexus-key":
        raise HTTPException(
            status_code=401,
            detail={"error": {"code": "auth_failed", "message": "Missing or invalid X-Nexus-Key header"}},
        )


# ---------------------------------------------------------------------------
# Validation error handler — turns pydantic errors into the Nexus format
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    detail = exc.detail
    if isinstance(detail, dict):
        return JSONResponse(status_code=exc.status_code, content=detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": "internal_error", "message": str(detail)}},
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/v1/chat")
async def chat_completions(
    request: Request,
    x_nexus_key: str | None = Header(None),
):
    _validate_auth(x_nexus_key)

    body = await request.json()
    print("=== /v1/chat inbound request ===")
    print(f"method={request.method} path={request.url.path}")
    print(f"x_nexus_key={x_nexus_key!r}")
    print(f"headers={dict(request.headers)}")
    print(f"body={json.dumps(body, default=str)}")

    if _is_litellm_legacy_custom_request(body):
        # Compatibility path for LiteLLM `provider=custom`.
        # Native Nexus chat requests should continue through ChatRequest parsing.
        print("detected_litellm_legacy_custom_request=true")
        return _make_litellm_legacy_custom_response(body)

    for param in UNSUPPORTED_PARAMS:
        if param in body:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_param", "message": f"Parameter '{param}' is not supported."}},
            )

    try:
        req = ChatRequest(**body)
    except Exception as e:
        print(f"chat_request_validation_error={e}")
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "invalid_param", "message": str(e)}},
        )

    if req.model != VALID_MODEL:
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "invalid_param", "message": f"Model must be '{VALID_MODEL}'."}},
        )

    for msg in req.messages:
        if msg.role not in ("user", "assistant"):
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_param", "message": f"Role '{msg.role}' is not supported. Use 'user' or 'assistant'."}},
            )

    if req.temperature < 0 or req.temperature > 100:
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "invalid_param", "message": "Temperature must be between 0 and 100."}},
        )

    if req.stop_sequences and len(req.stop_sequences) > 4:
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "invalid_param", "message": "Maximum 4 stop sequences allowed."}},
        )

    input_tokens = _count_input_tokens(req.messages)

    # ---- Streaming ----
    if req.stream:
        return EventSourceResponse(_stream_response(req, input_tokens))

    # ---- Tool call ----
    if req.tools:
        results = [_make_tool_response(req.tools, input_tokens) for _ in range(req.num_completions)]
        if req.num_completions == 1:
            return results[0].model_dump()
        return [r.model_dump() for r in results]

    # ---- JSON / structured output ----
    if req.output_schema:
        results = [_make_json_response(req.output_schema, input_tokens) for _ in range(req.num_completions)]
        if req.num_completions == 1:
            return results[0].model_dump()
        return [r.model_dump() for r in results]

    if req.output_mode == "json":
        results = [_make_json_response(None, input_tokens) for _ in range(req.num_completions)]
        if req.num_completions == 1:
            return results[0].model_dump()
        return [r.model_dump() for r in results]

    # ---- Standard text response ----
    results = []
    for _ in range(req.num_completions):
        text = _generate_mock_text(req.max_completion_tokens)
        results.append(_make_text_response(text, input_tokens))

    if req.num_completions == 1:
        return results[0].model_dump()
    return [r.model_dump() for r in results]


async def _stream_response(req: ChatRequest, input_tokens: int):
    text = _generate_mock_text(req.max_completion_tokens)
    words = text.split()
    output_tokens = 0

    for i, word in enumerate(words):
        delta = word if i == 0 else f" {word}"
        output_tokens += 1
        yield {"data": json.dumps({"delta": delta, "done": False})}
        await asyncio.sleep(0.05)

    yield {
        "data": json.dumps({
            "done": True,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        })
    }


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions_openai_compat(
    request: Request,
    x_nexus_key: str | None = Header(None),
):
    """OpenAI-compatible /v1/chat/completions endpoint (alias for /v1/chat)"""
    return await chat_completions(request, x_nexus_key)


@app.post("/chat/completions")
async def chat_completions_no_prefix(
    request: Request,
    x_nexus_key: str | None = Header(None),
):
    """Support /chat/completions without /v1 prefix"""
    return await chat_completions(request, x_nexus_key)


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
