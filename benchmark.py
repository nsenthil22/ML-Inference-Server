from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class ScenarioResult:
    name: str
    concurrency: int
    request_size: int
    disable_batching: bool
    repeated_inputs: bool
    requests: int
    throughput_rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    cache_hit_rate: float
    avg_batch_size: float
    system_utilization: dict[str, Any] | None


def build_inputs(pool_size: int) -> list[str]:
    return [f"sample inference payload {idx % 7} from pool {idx}" for idx in range(pool_size)]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, round((len(values) - 1) * pct)))
    return values[index]


async def issue_request(
    client: httpx.AsyncClient,
    url: str,
    texts: list[str],
    disable_batching: bool,
) -> float:
    started = time.perf_counter()
    response = await client.post(url, json={"inputs": texts, "disable_batching": disable_batching})
    response.raise_for_status()
    return (time.perf_counter() - started) * 1000


async def fetch_metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
    response = await client.get(f"{base_url}/metrics")
    response.raise_for_status()
    return response.json()


def metric_delta(before: dict[str, Any], after: dict[str, Any], key: str) -> float:
    return float(after.get(key, 0) - before.get(key, 0))


async def run_scenario(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    name: str,
    requests: int,
    concurrency: int,
    pool_size: int,
    request_size: int,
    disable_batching: bool,
    repeated_inputs: bool,
) -> ScenarioResult:
    texts = build_inputs(pool_size)
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    before_metrics = await fetch_metrics(client, base_url)

    async def worker(text_batch: list[str]) -> None:
        async with semaphore:
            latency = await issue_request(client, f"{base_url}/infer", text_batch, disable_batching)
            latencies.append(latency)

    def build_request_payload() -> list[str]:
        if repeated_inputs:
            seed = random.choice(texts)
            return [seed for _ in range(request_size)]
        return [random.choice(texts) for _ in range(request_size)]

    started = time.perf_counter()
    await asyncio.gather(*(worker(build_request_payload()) for _ in range(requests)))
    elapsed = time.perf_counter() - started
    after_metrics = await fetch_metrics(client, base_url)

    latencies.sort()
    throughput = requests / elapsed
    return ScenarioResult(
        name=name,
        concurrency=concurrency,
        request_size=request_size,
        disable_batching=disable_batching,
        repeated_inputs=repeated_inputs,
        requests=requests,
        throughput_rps=round(throughput, 2),
        p50_ms=round(statistics.median(latencies), 2),
        p95_ms=round(percentile(latencies, 0.95), 2),
        p99_ms=round(percentile(latencies, 0.99), 2),
        cache_hit_rate=round(after_metrics["cache_hit_rate"], 4),
        avg_batch_size=round(
            metric_delta(before_metrics, after_metrics, "total_submitted")
            and metric_delta(before_metrics, after_metrics, "total_submitted")
            / max(metric_delta(before_metrics, after_metrics, "batches_dispatched"), 1.0)
            or 0.0,
            2,
        ),
        system_utilization=after_metrics.get("system_utilization"),
    )


def print_results(results: list[ScenarioResult]) -> None:
    print("Benchmark complete")
    print()
    print("name | conc | req_size | batching | repeated | thrpt_rps | p50_ms | p95_ms | p99_ms | cache_hit_rate | avg_batch_size")
    for result in results:
        batching_mode = "off" if result.disable_batching else "dynamic"
        repeated = "yes" if result.repeated_inputs else "no"
        print(
            f"{result.name} | {result.concurrency} | {result.request_size} | "
            f"{batching_mode} | {repeated} | {result.throughput_rps:.2f} | "
            f"{result.p50_ms:.2f} | {result.p95_ms:.2f} | {result.p99_ms:.2f} | "
            f"{result.cache_hit_rate:.4f} | {result.avg_batch_size:.2f}"
        )

    by_concurrency = {
        result.concurrency: result
        for result in results
        if result.name.startswith("single-dynamic")
    }
    baseline = {
        result.concurrency: result
        for result in results
        if result.name.startswith("single-no-batching")
    }
    if by_concurrency and baseline:
        print()
        print("Batching efficiency vs no batching")
        print("concurrency | p50_improvement_pct | p95_improvement_pct | throughput_gain_pct")
        for concurrency in sorted(by_concurrency):
            if concurrency not in baseline:
                continue
            dynamic = by_concurrency[concurrency]
            no_batch = baseline[concurrency]
            p50_gain = ((no_batch.p50_ms - dynamic.p50_ms) / no_batch.p50_ms) * 100 if no_batch.p50_ms else 0.0
            p95_gain = ((no_batch.p95_ms - dynamic.p95_ms) / no_batch.p95_ms) * 100 if no_batch.p95_ms else 0.0
            throughput_gain = (
                ((dynamic.throughput_rps - no_batch.throughput_rps) / no_batch.throughput_rps) * 100
                if no_batch.throughput_rps
                else 0.0
            )
            print(f"{concurrency} | {p50_gain:.2f} | {p95_gain:.2f} | {throughput_gain:.2f}")

    utilization = next((result.system_utilization for result in reversed(results) if result.system_utilization), None)
    if utilization:
        print()
        print("System utilization snapshot")
        print(json.dumps(utilization, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the ML inference server under concurrent load.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency-levels", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--pool-size", type=int, default=32)
    parser.add_argument("--batched-request-size", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    async def main() -> None:
        results: list[ScenarioResult] = []
        async with httpx.AsyncClient(timeout=60.0) as client:
            for concurrency in args.concurrency_levels:
                results.append(
                    await run_scenario(
                        client,
                        base_url=args.base_url,
                        name=f"single-no-batching-c{concurrency}",
                        requests=args.requests,
                        concurrency=concurrency,
                        pool_size=args.pool_size,
                        request_size=1,
                        disable_batching=True,
                        repeated_inputs=False,
                    )
                )
                results.append(
                    await run_scenario(
                        client,
                        base_url=args.base_url,
                        name=f"single-dynamic-c{concurrency}",
                        requests=args.requests,
                        concurrency=concurrency,
                        pool_size=args.pool_size,
                        request_size=1,
                        disable_batching=False,
                        repeated_inputs=False,
                    )
                )
                results.append(
                    await run_scenario(
                        client,
                        base_url=args.base_url,
                        name=f"batched-dynamic-c{concurrency}",
                        requests=args.requests,
                        concurrency=concurrency,
                        pool_size=args.pool_size,
                        request_size=args.batched_request_size,
                        disable_batching=False,
                        repeated_inputs=False,
                    )
                )
                results.append(
                    await run_scenario(
                        client,
                        base_url=args.base_url,
                        name=f"cache-repeat-c{concurrency}",
                        requests=args.requests,
                        concurrency=concurrency,
                        pool_size=max(1, min(args.pool_size, 8)),
                        request_size=1,
                        disable_batching=False,
                        repeated_inputs=True,
                    )
                )
        print_results(results)

    asyncio.run(main())
