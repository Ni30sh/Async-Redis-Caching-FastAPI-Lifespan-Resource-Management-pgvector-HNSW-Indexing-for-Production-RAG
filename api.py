import asyncio
import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, List

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", "10"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "900"))
CACHE_KEY_PREFIX = "smartrag:query:"


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


class SourceReference(BaseModel):
    id: str
    source: str
    page: Any = None
    similarity: float | None = None


class AnswerResponse(BaseModel):
    answer: str
    sources: List[SourceReference]
    cache_hit: bool
    latency_ms: float


def normalize_query(question: str) -> str:
    return question.strip().lower()


def build_cache_key(question: str, top_k: int) -> str:
    normalized = normalize_query(question)
    digest = hashlib.sha256(f"{normalized}|top_k={top_k}".encode("utf-8")).hexdigest()
    return f"{CACHE_KEY_PREFIX}{digest}"


def create_redis_client(
    redis_url: str = REDIS_URL,
    max_connections: int = REDIS_MAX_CONNECTIONS,
) -> redis.Redis:
    return redis.from_url(
        redis_url,
        max_connections=max_connections,
        decode_responses=True,
    )


def init_rag_services():
    from rag_core import (
        EmbeddingManager,
        VectorStore,
        build_or_update_index,
        init_optional_llm,
    )

    embedding_manager = EmbeddingManager()
    vector_store = VectorStore()
    if vector_store.count() == 0:
        build_or_update_index(embedding_manager, vector_store)
    return embedding_manager, vector_store, init_optional_llm()


def retrieve(*args, **kwargs):
    from rag_core import retrieve as retrieve_from_store

    return retrieve_from_store(*args, **kwargs)


def generate_answer(*args, **kwargs):
    from rag_core import generate_answer as answer_from_context

    return answer_from_context(*args, **kwargs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    redis_client = create_redis_client()
    app.state.redis = redis_client
    app.state.rag_services = await asyncio.to_thread(init_rag_services)
    try:
        yield
    finally:
        await redis_client.aclose()


app = FastAPI(title="SmartRAG API", lifespan=lifespan)


def _get_rag_services(request: Request):
    services = getattr(request.app.state, "rag_services", None)
    if services is None:
        raise HTTPException(
            status_code=503,
            detail="RAG services are not initialized. Ensure the FastAPI lifespan ran.",
        )
    return services


async def _handle_query(payload: AnswerRequest, request: Request) -> AnswerResponse:
    start = time.perf_counter()
    cache_key = build_cache_key(payload.question, payload.top_k)
    redis_client: redis.Redis | None = getattr(request.app.state, "redis", None)

    if redis_client is not None:
        try:
            cached = await redis_client.get(cache_key)
            if cached is not None:
                data = json.loads(cached)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                return AnswerResponse(
                    answer=data["answer"],
                    sources=[SourceReference(**src) for src in data["sources"]],
                    cache_hit=True,
                    latency_ms=latency_ms,
                )
        except Exception as exc:
            logger.warning("Redis cache read failed for key %s: %s", cache_key, exc)

    embedding_manager, vector_store, llm = _get_rag_services(request)
    results = await asyncio.to_thread(
        retrieve,
        vector_store,
        embedding_manager,
        payload.question,
        top_k=payload.top_k,
    )
    if not results:
        answer = "No relevant context found."
        sources: List[SourceReference] = []
    else:
        context = "\n\n".join(result["content"] for result in results)
        answer = await asyncio.to_thread(generate_answer, llm, payload.question, context)
        sources = []
        for result in results:
            metadata = result.get("metadata") or {}
            sources.append(
                SourceReference(
                    id=result["id"],
                    source=metadata.get("source_file") or metadata.get("source") or "unknown",
                    page=metadata.get("page"),
                    similarity=result.get("similarity"),
                )
            )

    if redis_client is not None and results:
        cache_payload = {
            "answer": answer,
            "sources": [src.model_dump() for src in sources],
        }
        try:
            await redis_client.set(
                cache_key,
                json.dumps(cache_payload),
                ex=CACHE_TTL_SECONDS,
            )
        except Exception as exc:
            logger.warning("Redis cache write failed for key %s: %s", cache_key, exc)

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return AnswerResponse(
        answer=answer,
        sources=sources,
        cache_hit=False,
        latency_ms=latency_ms,
    )


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(payload: AnswerRequest, request: Request):
    return await _handle_query(payload, request)


@app.post("/answer", response_model=AnswerResponse)
async def answer_question(payload: AnswerRequest, request: Request):
    return await _handle_query(payload, request)


@app.get("/health")
async def health_check(request: Request):
    redis_connected = False
    redis_client: redis.Redis | None = getattr(request.app.state, "redis", None)
    if redis_client is not None:
        try:
            redis_connected = bool(await redis_client.ping())
        except Exception:
            redis_connected = False

    services = getattr(request.app.state, "rag_services", None)
    documents_indexed = services[1].count() if services is not None else None
    return {
        "status": "ok",
        "redis_connected": redis_connected,
        "documents_indexed": documents_indexed,
    }
