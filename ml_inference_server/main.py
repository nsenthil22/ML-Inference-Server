from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .config import get_settings
from .schemas import HealthResponse, InferenceRequest, InferenceResponse, MetricsResponse, Prediction
from .service import InferenceOrchestrator

settings = get_settings()
orchestrator = InferenceOrchestrator(settings=settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await orchestrator.start()
    try:
        yield
    finally:
        await orchestrator.stop()


app = FastAPI(title="ML Inference Server", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", backend=settings.model_backend)


@app.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    return MetricsResponse(**orchestrator.metrics())


@app.post("/infer", response_model=InferenceResponse)
async def infer(payload: InferenceRequest) -> InferenceResponse:
    if payload.disable_batching:
        predictions, batch_size = await orchestrator.infer_many_no_batching(payload.inputs)
    else:
        predictions, batch_size = await orchestrator.infer_many(payload.inputs)
    return InferenceResponse(
        predictions=[Prediction(**prediction) for prediction in predictions],
        batch_size=batch_size,
    )
