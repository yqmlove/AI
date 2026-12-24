"""
Load test for an OpenAI-compatible LLM server (vLLM, Ollama, ...)

For each concurrency level, send a batch of streaming requests and measure:
  - TTFT   time to first token
  - TPOT   time per output token
  - E2E    end-to-end latency of a single request
  - throughput: output tokens/s and requests/s for the whole server
  - peak queue length and KV cache usage from vLLM's /metrics (if available)

Usage:
    conda activate lolo_ai
    python benchmark.py                                   # default: local vLLM, concurrency 1,2,4,8
    python benchmark.py --concurrency 1,2,4,8,16
    python benchmark.py --base-url http://localhost:11434/v1 \
        --model hf.co/AaryanK/Qwen3.5-0.8B-GGUF:Q4_K_M \
        --metrics-url "" --no-ignore-eos --tag ollama-p8  # Ollama baseline (no /metrics, no ignore_eos)

Results are printed as a table and appended to results.csv (the tag column labels each configuration).
"""

import argparse
import asyncio
import csv
import os
import time

import httpx
from openai import AsyncOpenAI

DEFAULT_PROMPT = "请详细介绍一下旧金山湾区的历史、地理和科技产业。"


def percentile(values, p):
    """Nearest-rank percentile. p in [0, 100]."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(p / 100.0 * len(s) + 0.5)) - 1))
    return s[k]


async def one_request(client, args):
    """Send one streaming request and return its timings."""
    extra_body = {}
    if args.ignore_eos:
        # Force exactly max_tokens output tokens so runs are comparable
        extra_body["ignore_eos"] = True

    start = time.perf_counter()
    first_token_time = None
    chunks = 0
    usage_tokens = None

    stream = await client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra_body or None,
    )
    async for chunk in stream:
        if chunk.usage is not None:
            usage_tokens = chunk.usage.completion_tokens
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        text = (delta.content or "") if delta else ""
        if not text:
            continue
        if first_token_time is None:
            first_token_time = time.perf_counter()
        chunks += 1
    end = time.perf_counter()

    # Prefer the server's token count; fall back to counting chunks
    out_tokens = usage_tokens if usage_tokens else chunks
    return {
        "start": start,
        "ttft": (first_token_time - start) if first_token_time else None,
        "e2e": end - start,
        "decode_time": (end - first_token_time) if first_token_time else None,
        "out_tokens": out_tokens,
    }


async def poll_metrics(metrics_url, stop_event, peaks):
    """Poll /metrics every 0.2 s during the run and keep the peak values."""
    if not metrics_url:
        return
    async with httpx.AsyncClient(timeout=2.0) as http:
        while not stop_event.is_set():
            try:
                resp = await http.get(metrics_url)
                for line in resp.text.splitlines():
                    if line.startswith("#"):
                        continue
                    for name in ("vllm:num_requests_running", "vllm:num_requests_waiting",
                                 "vllm:kv_cache_usage_perc"):
                        # match the metric itself, not sub-metrics such as *_by_reason
                        # Match the metric itself, not sub-metrics such as ..._by_reason
                        if line.startswith(name + "{") or line.startswith(name + " "):
                            value = float(line.rsplit(" ", 1)[1])
                            peaks[name] = max(peaks.get(name, 0.0), value)
            except Exception:
                pass  # metrics are optional; a failed read does not affect the load test
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=0.2)
            except asyncio.TimeoutError:
                pass


async def run_level(client, args, concurrency, num_requests):
    """Run num_requests requests with at most `concurrency` in flight."""
    sem = asyncio.Semaphore(concurrency)
    results = []
    errors = 0

    async def worker():
        nonlocal errors
        async with sem:
            try:
                results.append(await one_request(client, args))
            except Exception as e:
                errors += 1
                print(f"    request failed: {e}")

    stop_event = asyncio.Event()
    peaks = {}
    poller = asyncio.create_task(poll_metrics(args.metrics_url, stop_event, peaks))

    wall_start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(num_requests)))
    wall = time.perf_counter() - wall_start

    stop_event.set()
    await poller

    ttfts = [r["ttft"] * 1000 for r in results if r["ttft"] is not None]
    e2es = [r["e2e"] * 1000 for r in results]
    tpots = [r["decode_time"] * 1000 / (r["out_tokens"] - 1)
             for r in results if r["decode_time"] is not None and r["out_tokens"] > 1]
    total_out = sum(r["out_tokens"] for r in results)

    return {
        "concurrency": concurrency,
        "requests": len(results),
        "errors": errors,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p99_ms": percentile(ttfts, 99),
        "tpot_p50_ms": percentile(tpots, 50),
        "tpot_p99_ms": percentile(tpots, 99),
        "e2e_p50_ms": percentile(e2es, 50),
        "e2e_p99_ms": percentile(e2es, 99),
        "avg_out_tokens": total_out / len(results) if results else 0.0,
        "output_tok_per_s": total_out / wall if wall > 0 else 0.0,
        "req_per_s": len(results) / wall if wall > 0 else 0.0,
        "peak_running": peaks.get("vllm:num_requests_running", float("nan")),
        "peak_waiting": peaks.get("vllm:num_requests_waiting", float("nan")),
        "peak_kv_usage_pct": peaks.get("vllm:kv_cache_usage_perc", float("nan")) * 100,
    }


def print_table(rows):
    headers = [
        ("concurrency", "concurrency", "{:d}"),
        ("requests", "requests", "{:d}"),
        ("errors", "errors", "{:d}"),
        ("ttft_p50_ms", "TTFT p50", "{:.0f}"),
        ("ttft_p99_ms", "TTFT p99", "{:.0f}"),
        ("tpot_p50_ms", "TPOT p50", "{:.1f}"),
        ("tpot_p99_ms", "TPOT p99", "{:.1f}"),
        ("e2e_p50_ms", "E2E p50", "{:.0f}"),
        ("avg_out_tokens", "avg out tokens", "{:.0f}"),
        ("output_tok_per_s", "output tok/s", "{:.1f}"),
        ("req_per_s", "req/s", "{:.2f}"),
        ("peak_running", "peak running", "{:.0f}"),
        ("peak_waiting", "peak waiting", "{:.0f}"),
        ("peak_kv_usage_pct", "peak KV %", "{:.0f}"),
    ]
    print()
    print(" | ".join(h[1] for h in headers))
    print("-" * 120)
    for row in rows:
        cells = []
        for key, _, fmt in headers:
            value = row[key]
            if isinstance(value, float) and value != value:  # NaN: not available
                cells.append("-")
            else:
                cells.append(fmt.format(value))
        print(" | ".join(cells))
    print("\nTimes in ms")


def save_csv(rows, path, tag, args):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        fieldnames = ["tag", "model", "max_tokens"] + list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        for row in rows:
            rounded = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}
            writer.writerow({"tag": tag, "model": args.model, "max_tokens": args.max_tokens, **rounded})
    print(f"Results appended to {path}")


async def main():
    parser = argparse.ArgumentParser(description="Load test an OpenAI-compatible LLM server")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-0.8B-MLX-4bit")
    parser.add_argument("--metrics-url", default="http://localhost:8000/metrics",
                        help="vLLM /metrics URL; pass an empty string \"\" for Ollama")
    parser.add_argument("--concurrency", default="1,2,4,8", help="comma-separated concurrency levels")
    parser.add_argument("--requests-per-level", type=int, default=0,
                        help="requests per level; default max(8, 4 x concurrency)")
    parser.add_argument("--warmup", type=int, default=3, help="warm-up requests, excluded from results")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false",
                        help="do not force max_tokens output tokens (for servers without ignore_eos, such as Ollama)")
    parser.add_argument("--tag", default="vllm-metal", help="label for this run, written to the CSV")
    parser.add_argument("--csv", default="results.csv")
    parser.add_argument("--api-key", default="not-needed",
                        help="API key, when testing through the gateway")
    args = parser.parse_args()

    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=300,
                         max_retries=0)  # no SDK retries, so each failure is counted once

    print(f"Warming up with {args.warmup} requests ...")
    for _ in range(args.warmup):
        await one_request(client, args)

    rows = []
    for c in levels:
        n = args.requests_per_level or max(8, 4 * c)
        print(f"Concurrency {c}, {n} requests ...")
        rows.append(await run_level(client, args, c, n))
        await asyncio.sleep(1)  # short pause between levels

    print_table(rows)
    save_csv(rows, args.csv, args.tag, args)


if __name__ == "__main__":
    asyncio.run(main())
