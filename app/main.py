from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.config import PROJECT_ROOT, ConfigError, RuntimeConfig, load_config
from app.inference import ChatValidationError, InferenceService
from app.rag import RetrievalUnavailable, MedicalRetriever, get_retriever
from app.rag.naive_rag import build_rag_messages, cited_answer_ids


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

try:
    runtime_config: RuntimeConfig = load_config()
except ConfigError:
    logger.exception("应用配置加载失败")
    raise

inference = InferenceService(runtime_config)
retriever: MedicalRetriever = get_retriever(runtime_config.retrieval)
STATIC_DIR = PROJECT_ROOT / "app" / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info(
        "Medical QA 已启动；默认模型=%s；模型按需加载",
        runtime_config.app.default_model,
    )
    yield
    inference.manager.unload()


app = FastAPI(
    title="MediQwen 医疗对话系统",
    version="1.5.0",
    description="支持本地小模型与服务器大模型切换的 Qwen 医疗对话服务",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def disable_stale_frontend_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("消息内容不能为空")
        return value


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(min_length=1, max_length=80)
    model_id: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    max_new_tokens: Optional[int] = Field(default=None, ge=32, le=2048)
    use_rag: bool = False


class SwitchModelRequest(BaseModel):
    model_id: str


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    statuses = inference.manager.all_status()
    return {
        "status": "ok",
        "default_model": runtime_config.app.default_model,
        "loaded_model": inference.manager.loaded_id,
        "ready_models": sum(1 for item in statuses if item["available"]),
        "runtime": inference.manager.runtime_status(),
    }


@app.get("/api/models")
async def list_models() -> dict:
    return {
        "default_model": runtime_config.app.default_model,
        "loaded_model": inference.manager.loaded_id,
        "models": inference.manager.all_status(),
    }


@app.post("/api/models/switch")
async def switch_model(request: SwitchModelRequest) -> dict:
    if request.model_id not in runtime_config.models:
        raise HTTPException(status_code=404, detail="模型不存在")
    try:
        model = await inference.switch_model(request.model_id)
    except Exception as exc:
        logger.exception("切换模型失败")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ok": True, "model": model}


@app.post("/api/retrieve")
async def retrieve(request: RetrieveRequest) -> dict:
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="检索问题不能为空")
    try:
        results = retriever.search(query, top_k=request.top_k)
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "query": query,
        "embedding_model": runtime_config.retrieval.embedding_model_path,
        "top_k": request.top_k or runtime_config.retrieval.top_k,
        "retrieval_channels": (
            ["dense", "lexical"]
            if runtime_config.retrieval.multi_channel
            else ["dense"]
        ),
        "fusion": (
            "rrf" if runtime_config.retrieval.multi_channel else "none"
        ),
        "results": results,
    }


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    selected_model = request.model_id or runtime_config.app.default_model
    if selected_model not in runtime_config.models:
        raise HTTPException(status_code=404, detail="模型不存在")
    if request.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="最后一条消息必须是用户问题")

    request_messages = [message.model_dump() for message in request.messages]
    rag_hits = []
    system_prompt = None
    if request.use_rag:
        try:
            rag_hits = await asyncio.to_thread(
                retriever.search,
                request_messages[-1]["content"],
                runtime_config.retrieval.top_k,
            )
        except RetrievalUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        rag_messages = build_rag_messages(
            request_messages,
            rag_hits,
            compact=runtime_config.models[selected_model].rag_aware_lora,
        )
        system_prompt = rag_messages[0]["content"]
        messages = rag_messages[1:]
    else:
        messages = _prepare_messages(request.messages)

    async def event_stream():
        answer_parts: List[str] = []
        try:
            if request.use_rag:
                yield _json_line(
                    {
                        "type": "sources",
                        "citations": rag_hits,
                    }
                )
            async for event in inference.stream_chat(
                model_id=selected_model,
                messages=messages,
                temperature=request.temperature,
                top_p=request.top_p,
                max_new_tokens=request.max_new_tokens,
                system_prompt=system_prompt,
            ):
                if event.get("type") == "delta":
                    answer_parts.append(event.get("content", ""))
                elif event.get("type") == "done" and request.use_rag:
                    event = {
                        **event,
                        "citations": rag_hits,
                        "used_citation_ids": cited_answer_ids(
                            "".join(answer_parts), rag_hits
                        ),
                    }
                yield _json_line(event)
        except ChatValidationError as exc:
            yield _json_line({"type": "error", "message": str(exc)})
        except Exception as exc:
            logger.exception("对话接口异常")
            yield _json_line({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


def _json_line(payload: dict) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False) + "\n"
