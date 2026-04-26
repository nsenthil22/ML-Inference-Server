from __future__ import annotations

import hashlib
import math
import os
import time
from typing import Any

_MODEL: Any = None
_BACKEND: str | None = None
_MODEL_NAME: str | None = None


def _resolve_backend(requested: str) -> str:
    if requested in {"mock", "transformers"}:
        return requested
    try:
        import transformers  # noqa: F401
    except ImportError:
        return "mock"
    return "transformers"


def _load_model(backend: str, model_name: str) -> Any:
    resolved = _resolve_backend(backend)
    if resolved == "mock":
        return {"backend": "mock"}

    from transformers import pipeline

    return pipeline(
        task="text-classification",
        model=model_name,
        top_k=None,
        device=int(os.getenv("MODEL_DEVICE", "-1")),
    )


def _ensure_model(backend: str, model_name: str) -> tuple[Any, str]:
    global _MODEL, _BACKEND, _MODEL_NAME

    resolved = _resolve_backend(backend)
    if _MODEL is None or _BACKEND != resolved or _MODEL_NAME != model_name:
        _MODEL = _load_model(backend=resolved, model_name=model_name)
        _BACKEND = resolved
        _MODEL_NAME = model_name
    return _MODEL, resolved


def _mock_predict(text: str) -> dict[str, Any]:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    score = int(digest[:8], 16) / 0xFFFFFFFF
    label = "POSITIVE" if score >= 0.5 else "NEGATIVE"
    return {
        "label": label,
        "score": round(score, 4),
        "token_estimate": max(1, math.ceil(len(text.split()) * 1.3)),
    }


def run_inference_batch(inputs: list[str], backend: str, model_name: str) -> list[dict[str, Any]]:
    model, resolved_backend = _ensure_model(backend=backend, model_name=model_name)
    started = time.perf_counter()

    if resolved_backend == "mock":
        predictions = [_mock_predict(text) for text in inputs]
    else:
        raw_outputs = model(inputs, truncation=True)
        predictions = []
        for item in raw_outputs:
            normalized = item[0] if isinstance(item, list) else item
            predictions.append(
                {
                    "label": normalized["label"],
                    "score": round(float(normalized["score"]), 4),
                }
            )

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return [
        {
            "prediction": prediction,
            "backend": resolved_backend,
            "worker_latency_ms": elapsed_ms,
        }
        for prediction in predictions
    ]
