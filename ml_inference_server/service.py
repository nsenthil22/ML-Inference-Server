from __future__ import annotations

import asyncio
import hashlib
import shutil
import subprocess
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from statistics import mean
from typing import Any

from .cache import TTLCache
from .config import Settings
from .model_worker import run_inference_batch


@dataclass
class PendingItem:
    key: str
    text: str


class InferenceOrchestrator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cache: TTLCache[dict[str, Any]] = TTLCache(
            max_items=settings.cache_max_items,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self._queue: asyncio.Queue[PendingItem] = asyncio.Queue()
        self._inflight: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._batch_task: asyncio.Task[None] | None = None
        self._executor, self.executor_mode = self._build_executor(settings.worker_processes)
        self._lock = asyncio.Lock()

        self.total_submitted = 0
        self.total_completed = 0
        self.batches_dispatched = 0
        self.batch_sizes: list[int] = []

    async def start(self) -> None:
        if self._batch_task is None:
            self._batch_task = asyncio.create_task(self._batch_loop(), name="batch-loop")

    async def stop(self) -> None:
        if self._batch_task is not None:
            self._batch_task.cancel()
            try:
                await self._batch_task
            except asyncio.CancelledError:
                pass
            self._batch_task = None
        self._executor.shutdown(wait=True, cancel_futures=True)

    async def infer_many(self, inputs: list[str]) -> tuple[list[dict[str, Any]], int]:
        batch_size = len(inputs)
        tasks = [self.infer_one(text) for text in inputs]
        return await asyncio.gather(*tasks), batch_size

    async def infer_many_no_batching(self, inputs: list[str]) -> tuple[list[dict[str, Any]], int]:
        tasks = [self._infer_one_without_batching(text) for text in inputs]
        return await asyncio.gather(*tasks), len(inputs)

    async def infer_one(self, text: str) -> dict[str, Any]:
        key = self._make_key(text)
        cached = self.cache.get(key)
        if cached is not None:
            return {**cached, "cached": True}

        async with self._lock:
            existing_future = self._inflight.get(key)
            if existing_future is None:
                loop = asyncio.get_running_loop()
                existing_future = loop.create_future()
                self._inflight[key] = existing_future
                await self._queue.put(PendingItem(key=key, text=text))
                self.total_submitted += 1

        result = await asyncio.shield(existing_future)
        return {**result, "cached": False}

    async def _batch_loop(self) -> None:
        while True:
            first_item = await self._queue.get()
            batch = [first_item]
            deadline = asyncio.get_running_loop().time() + (self.settings.batch_timeout_ms / 1000)

            while len(batch) < self.settings.max_batch_size:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    next_item = await asyncio.wait_for(self._queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    break
                batch.append(next_item)

            await self._dispatch_batch(batch)

    async def _dispatch_batch(self, batch: list[PendingItem]) -> None:
        self.batches_dispatched += 1
        self.batch_sizes.append(len(batch))
        loop = asyncio.get_running_loop()
        try:
            outputs = await loop.run_in_executor(
                self._executor,
                run_inference_batch,
                [item.text for item in batch],
                self.settings.model_backend,
                self.settings.model_name,
            )
        except Exception as exc:
            for item in batch:
                future = self._inflight.pop(item.key, None)
                if future is not None and not future.done():
                    future.set_exception(exc)
            raise

        for item, output in zip(batch, outputs, strict=True):
            result = {"input_text": item.text, "output": output}
            self.cache.set(item.key, result)
            future = self._inflight.pop(item.key, None)
            if future is not None and not future.done():
                future.set_result(result)
                self.total_completed += 1

    def metrics(self) -> dict[str, Any]:
        avg_batch_size = mean(self.batch_sizes) if self.batch_sizes else 0.0
        cache_lookups = self.cache.hits + self.cache.misses
        return {
            "executor_mode": self.executor_mode,
            "pending_queue": self._queue.qsize(),
            "cache_entries": len(self.cache),
            "cache_hits": self.cache.hits,
            "cache_misses": self.cache.misses,
            "cache_hit_rate": round(self.cache.hits / cache_lookups, 4) if cache_lookups else 0.0,
            "total_submitted": self.total_submitted,
            "total_completed": self.total_completed,
            "batches_dispatched": self.batches_dispatched,
            "avg_batch_size": round(avg_batch_size, 2),
            "system_utilization": self._system_utilization(),
        }

    @staticmethod
    def _make_key(text: str) -> str:
        return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()

    @staticmethod
    def _build_executor(worker_processes: int) -> tuple[Executor, str]:
        try:
            return ProcessPoolExecutor(max_workers=worker_processes), "process"
        except (NotImplementedError, PermissionError):
            return ThreadPoolExecutor(max_workers=worker_processes), "thread-fallback"

    async def _infer_one_without_batching(self, text: str) -> dict[str, Any]:
        key = self._make_key(text)
        cached = self.cache.get(key)
        if cached is not None:
            return {**cached, "cached": True}

        self.total_submitted += 1
        loop = asyncio.get_running_loop()
        output = await loop.run_in_executor(
            self._executor,
            run_inference_batch,
            [text],
            self.settings.model_backend,
            self.settings.model_name,
        )
        self.batches_dispatched += 1
        self.batch_sizes.append(1)
        result = {"input_text": text, "output": output[0]}
        self.cache.set(key, result)
        self.total_completed += 1
        return {**result, "cached": False}

    @staticmethod
    def _system_utilization() -> dict[str, Any] | None:
        utilization: dict[str, Any] = {}

        try:
            import psutil  # type: ignore

            process = psutil.Process()
            utilization["cpu"] = {
                "system_percent": psutil.cpu_percent(interval=None),
                "process_percent": round(process.cpu_percent(interval=None), 2),
                "process_rss_mb": round(process.memory_info().rss / (1024 * 1024), 2),
            }
        except ImportError:
            pass

        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                completed = subprocess.run(
                    [
                        nvidia_smi,
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rows = []
                for line in completed.stdout.splitlines():
                    if not line.strip():
                        continue
                    gpu_util, mem_used, mem_total = [part.strip() for part in line.split(",")]
                    rows.append(
                        {
                            "gpu_percent": float(gpu_util),
                            "memory_used_mb": float(mem_used),
                            "memory_total_mb": float(mem_total),
                        }
                    )
                if rows:
                    utilization["gpu"] = rows
            except (subprocess.SubprocessError, ValueError):
                pass

        return utilization or None
