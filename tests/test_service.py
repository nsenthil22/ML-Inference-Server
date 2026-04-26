import asyncio

from ml_inference_server.config import Settings
from ml_inference_server.service import InferenceOrchestrator


async def _test_repeated_inputs_use_cache() -> None:
    orchestrator = InferenceOrchestrator(
        Settings(model_backend="mock", max_batch_size=4, batch_timeout_ms=10, worker_processes=1)
    )
    await orchestrator.start()

    try:
        first = await orchestrator.infer_one("hello world")
        second = await orchestrator.infer_one("hello world")
    finally:
        await orchestrator.stop()

    assert first["output"]["prediction"]["label"] in {"POSITIVE", "NEGATIVE"}
    assert first["cached"] is False
    assert second["cached"] is True


def test_repeated_inputs_use_cache() -> None:
    asyncio.run(_test_repeated_inputs_use_cache())


async def _test_batched_requests_are_grouped() -> None:
    orchestrator = InferenceOrchestrator(
        Settings(model_backend="mock", max_batch_size=8, batch_timeout_ms=25, worker_processes=1)
    )
    await orchestrator.start()

    try:
        results = await asyncio.gather(
            orchestrator.infer_one("alpha"),
            orchestrator.infer_one("beta"),
            orchestrator.infer_one("gamma"),
        )
    finally:
        await orchestrator.stop()

    assert len(results) == 3
    assert orchestrator.batches_dispatched == 1
    assert orchestrator.batch_sizes == [3]


def test_batched_requests_are_grouped() -> None:
    asyncio.run(_test_batched_requests_are_grouped())


async def _test_disable_batching_and_metrics() -> None:
    orchestrator = InferenceOrchestrator(
        Settings(model_backend="mock", max_batch_size=8, batch_timeout_ms=25, worker_processes=1)
    )
    await orchestrator.start()

    try:
        results, batch_size = await orchestrator.infer_many_no_batching(["one", "two"])
        cached = await orchestrator.infer_one("one")
        metrics = orchestrator.metrics()
    finally:
        await orchestrator.stop()

    assert batch_size == 2
    assert len(results) == 2
    assert orchestrator.batch_sizes == [1, 1]
    assert cached["cached"] is True
    assert metrics["cache_hit_rate"] > 0


def test_disable_batching_and_metrics() -> None:
    asyncio.run(_test_disable_batching_and_metrics())
