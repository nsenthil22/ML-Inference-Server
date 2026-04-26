# ML Inference Server

A high-performance model serving system built with FastAPI, asyncio, and multi-process workers. It supports dynamic batching, async request handling, result caching, and concurrent load benchmarking.

## Features

- Dynamic micro-batching with configurable batch size and wait window
- Async request queue so request handlers stay non-blocking
- TTL cache plus in-flight de-duplication for repeated prompts
- Horizontal scaling across multiple model worker processes
- Metrics endpoint for cache, queue, latency, and worker utilization snapshots
- Concurrent benchmark client for latency and throughput measurement
- Automatic thread fallback on platforms where process semaphores are unavailable
- Pluggable model backend:
  - `auto`: use Hugging Face if installed, otherwise fall back to a deterministic mock model
  - `transformers`: run a real Hugging Face text-classification pipeline
  - `mock`: deterministic CPU-light backend for local testing

## Quickstart

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

To enable a real Hugging Face model:

```bash
pip install -e ".[model]"
export MODEL_BACKEND=transformers
export MODEL_NAME=distilbert-base-uncased-finetuned-sst-2-english
```

Run the server:

```bash
uvicorn ml_inference_server.main:app --reload
```

Send a request:

```bash
curl -X POST http://127.0.0.1:8000/infer \
  -H "content-type: application/json" \
  -d '{"inputs":["this system is fast","this system is fast","latency matters"]}'
```

Inspect runtime stats:

```bash
curl http://127.0.0.1:8000/metrics
```

Run the benchmark:

```bash
.venv/bin/python benchmark.py --requests 200 --concurrency-levels 1 8 32 64
```

## Environment Variables

- `MODEL_BACKEND`: `auto`, `transformers`, or `mock`
- `MODEL_NAME`: Hugging Face model id
- `MAX_BATCH_SIZE`: max requests per batch
- `BATCH_TIMEOUT_MS`: micro-batch collection window
- `WORKER_PROCESSES`: number of model worker processes
- `CACHE_TTL_SECONDS`: cache time-to-live
- `CACHE_MAX_ITEMS`: cache capacity

## Benchmark Outputs

The benchmark now prints:

- Throughput in requests/sec at concurrency levels `1`, `8`, `32`, and `64`
- Latency percentiles `p50`, `p95`, and `p99`
- Single-request dynamic batching vs no-batching efficiency deltas
- Batched-request latency for multi-input calls
- Cache hit rate for repeated-input scenarios
- Optional CPU/GPU utilization snapshots when `psutil` or `nvidia-smi` is available

## Architecture

1. FastAPI accepts inference requests and immediately hands each prompt to an async orchestrator.
2. The orchestrator first checks the result cache and then coalesces duplicate in-flight prompts.
3. A batch scheduler drains the pending queue into micro-batches based on size and time thresholds.
4. Each batch is dispatched to a `ProcessPoolExecutor`, where worker processes keep model state local.
5. Results are fanned back out to waiting request futures and cached for future hits.

This gives you a good portfolio story around ML systems design, queueing, batching, model execution, and benchmarking.
