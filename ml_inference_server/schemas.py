from typing import Any

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    inputs: list[str] = Field(min_length=1, max_length=256)
    disable_batching: bool = False


class Prediction(BaseModel):
    input_text: str
    output: dict[str, Any]
    cached: bool = False


class InferenceResponse(BaseModel):
    predictions: list[Prediction]
    batch_size: int


class HealthResponse(BaseModel):
    status: str
    backend: str


class MetricsResponse(BaseModel):
    executor_mode: str
    pending_queue: int
    cache_entries: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    total_submitted: int
    total_completed: int
    batches_dispatched: int
    avg_batch_size: float
    system_utilization: dict[str, Any] | None = None
