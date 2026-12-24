# LLM Inference Serving on Apple Silicon

An LLM inference service built and measured end to end. It serves a small open-weight LLM locally with **vLLM (vllm-metal)** on an **8 GB Apple Silicon Mac**, exposes an OpenAI-compatible API, and establishes a single-request latency baseline. Load testing, an API gateway and monitoring build on this foundation.

**Built on top of this service:** [RAG over AWS IoT Core for LoRaWAN documentation](../lorawan-rag/README.md), a question-answering system that sends its generation requests through the gateway below. Hybrid retrieval plus reranking reaches 86% answer accuracy on a 32-question evaluation set.

## Environment

| Item | Value |
|---|---|
| Machine | Apple Silicon Mac, **8 GB unified memory** |
| OS | macOS 26.6.2 |
| Inference engine | vllm-metal 0.35.0 (vLLM's official Apple Silicon plugin, installed via Homebrew) |
| Model | `mlx-community/Qwen3.5-0.8B-MLX-4bit` (4-bit MLX quantization of Qwen3.5-0.8B) |
| Client | OpenAI Python SDK pointed at `http://localhost:8000/v1` |

## Launch command

```bash
vllm serve mlx-community/Qwen3.5-0.8B-MLX-4bit \
  --host 127.0.0.1 \
  --kv-cache-memory-bytes 268435456 \
  --max-model-len 1024 \
  --max-num-seqs 8
```

- `--kv-cache-memory-bytes 268435456` pins the KV cache pool to 256 MiB instead of deriving it from `--gpu-memory-utilization` (see troubleshooting below).
- `--max-num-seqs 8` caps the batch at 8 sequences, the measured optimum (see load testing and tuning below).
- `--host 127.0.0.1` keeps the server local; the default binds to `0.0.0.0`, which exposes it to the whole network.

## Troubleshooting: fitting a KV cache into 8 GB

The engine started only on the fourth attempt. Each failure was the same error (`not enough Metal memory for KV cache ... kv_budget=0.00GB`), but for a different reason.

| # | Change | What the logs showed | Result |
|---|---|---|---|
| 1 | Full-precision model, `--gpu-memory-utilization 0.5` | Budget 2.86 GB = weights 1.71 GB + overhead 0.88 GB, leaving ~0.27 GB. Only 0.7 GiB physical memory was free, and the startup probe saw the OS compress and swap memory, so the KV pool was cut to 0. | Failed |
| 2 | Switched to the 4-bit model | Weights dropped from 1.71 GB to **0.63 GB**, but KV was still 0. `sysctl vm.swapusage` showed **7.7 GB of swap in use** and only 213 MB of RAM unused. | Failed |
| 3 | Rebooted (swap cleared) | The probe forced 512 MiB resident; the OS still compressed 213 MiB, so the planned 1.28 GB KV pool was sized down to 0. | Failed |
| 4 | Pinned the pool with `--kv-cache-memory-bytes` (256 MiB) | The probe forced 256 MiB with **no compression and no swap**. | **Started** |

**What the engine allocated (from the startup log and `/metrics`):**

- KV cache pool: 256 MiB → **5,120 tokens**, about 9 blocks of 544 tokens each
- **Maximum concurrency: 5 requests** at 1,024 tokens per request
- Prefix caching and chunked prefill enabled

**Lessons**

- The memory math from first principles held up: 0.8B parameters × 2 bytes ≈ 1.6 GB for full-precision weights (measured 1.71 GB); 4-bit quantization brought this down to 0.63 GB.
- The KV cache gets what is left of the budget after weights *and* activation overhead (0.9–1.1 GB here, larger than the 4-bit weights themselves).
- On unified memory, the GPU budget competes with every other app. Free memory reported by the OS is not the same as memory that can be made resident without compression or swap, and vllm-metal's startup probe checks the latter.
- Sizing the pool explicitly is the reliable fix on a small machine: it keeps the probe small and makes capacity predictable (5,120 tokens → 5 concurrent 1K-token requests).
- Qwen3.5 is a hybrid model (only some layers use standard attention), so it needs less KV memory per token than a pure Transformer of the same size: the 256 MiB pool works out to ~51 KiB per token, including the state kept by the non-attention layers.

## Baseline: single-request latency

Four consecutive runs of the same streaming request (short prompt, ~100–130 output tokens) through the OpenAI SDK:

| Run | TTFT | TPOT (approx.) | Note |
|---|---|---|---|
| 1 | 1,748 ms | 11.8 ms | Cold start |
| 2 | 499 ms | 13.1 ms | Warming up |
| 3 | 189 ms | 11.8 ms | Steady state |
| 4 | 175 ms | 12.6 ms | Steady state |

**Steady-state baseline: TTFT ≈ 180 ms, TPOT ≈ 12 ms (≈ 80 output tokens/s for one request).**

- The first request pays one-time costs (kernel loading, first allocation of KV cache memory), so benchmarks must send warm-up requests and exclude them.
- TPOT is stable across runs because every decode step does roughly the same work; TTFT also includes HTTP, chat-template, tokenization and scheduling overhead, not only prefill.
- TPOT is approximated from streamed chunks (one chunk ≈ one token).

## Load testing and tuning

Closed-loop load test with `benchmark.py` (asyncio + OpenAI SDK): a fixed number of concurrent clients, each request generating exactly 128 tokens (`ignore_eos`), 3 warm-up requests excluded, and at least max(8, 4 × concurrency) requests per level. Queue length and KV cache usage are sampled from `/metrics` every 0.2 s during each run.

### Batching: throughput vs. latency (`--max-num-seqs 8`)

| Concurrency | Output throughput | vs. 1 request | TPOT p50 | TTFT p50 |
|---|---|---|---|---|
| 1 | 96.7 tok/s | 1.0× | 10.0 ms | 52 ms |
| 2 | 145.2 tok/s | 1.5× | 13.0 ms | 94 ms |
| 4 | 234.8 tok/s | 2.4× | 15.8 ms | 137 ms |
| 8 | 349.9 tok/s | **3.6×** | 20.3 ms | 206 ms |

Decode is memory-bandwidth bound: every step reads all weights once, so batching 8 requests spreads that read across 8 tokens. Throughput rises 3.6× while each request's per-token latency doubles.

### What limits concurrency

| Config | Concurrency | Running / waiting (peak) | Throughput | TTFT p50 | TPOT p50 | Limiting factor |
|---|---|---|---|---|---|---|
| `--max-num-seqs 4` | 8 | 4 / 4 | 219.1 tok/s | 2,385 ms | 17.2 ms | `max-num-seqs` |
| `--max-num-seqs 8` | 8 | 8 / 0 | 349.9 tok/s | 206 ms | 20.3 ms | none |
| `--max-num-seqs 16` | 16 | 9 / 7 | 256.0–264.9 tok/s | 4,413–4,416 ms | 31.3–31.6 ms | KV cache memory |

- Raising `max-num-seqs` from 4 to 8 cleared the queue: **+60% throughput and 91% lower TTFT** at concurrency 8.
- Raising it to 16 moved the limit to KV memory. Each request occupies one 544-token block, so the 256 MiB pool holds about 9 sequences (peak KV usage 92%); the other 7 wait, and TTFT grows to 4.4 s.

### Why throughput drops past 8 sequences

At concurrency 16, throughput fell *below* concurrency 8, and a rerun reproduced it within 3%. Each hypothesis was checked against data:

1. **Preemption?** `vllm:num_preemptions_total` stayed at 0 after 99 requests. Ruled out: every request fits in a single block, so none needs to grow.
2. **Host memory pressure?** Swap in use did not grow during the run (3,854 → 3,819 MB). Ruled out.
3. **Queue-driven prefill interference vs. batch size itself?** Ran concurrency 7 / 8 / 9 with `--max-num-seqs 16`, so that 9 sequences run with no queue:

| Concurrency | Running / waiting (peak) | TPOT p50 | Change | Throughput |
|---|---|---|---|---|
| 7 | 7 / 0 | 21.1 ms | — | 310.4 tok/s |
| 8 | 8 / 0 | 22.6 ms | +7% | **329.3 tok/s** |
| 9 | 9 / 0 | 30.2 ms | **+34%** | 278.5 tok/s |

The slowdown comes from the batch growing from 8 to 9 sequences, not from queueing. Queueing only adds TTFT (0.25 s at concurrency 9 vs. 4.4 s at 16, with nearly the same TPOT). A step change like this is consistent with the decode batch being padded to a larger size once it exceeds 8; this is a hypothesis that has not yet been confirmed in the vllm-metal source.

### Chosen configuration

**`--max-num-seqs 8`**: the highest throughput (330–350 tok/s, 3.6× a single request) with TTFT ≈ 0.2 s when nothing is queued. The KV capacity calculation suggested 9 sequences, but the measured optimum is 8, so the limit had to be found empirically. Beyond 8 concurrent requests, extra load only adds queueing or slows every user down, which is why the gateway should cap concurrency in front of the engine.

**Measurement notes:** identical configurations differ by 5–10% between runs (for example 350 vs. 324–329 tok/s at concurrency 8), so differences below ~10% are not treated as real. On an 8 GB machine, results depend on what else is running; all runs were made with other apps closed, and the startup log's `available` / `compressed` values were checked before each run.

## Comparison with Ollama

The same benchmark was run against Ollama 0.24.0 with the same model at a similar quantization (`hf.co/AaryanK/Qwen3.5-0.8B-GGUF:Q4_K_M`), with `OLLAMA_NUM_PARALLEL=8` and `OLLAMA_CONTEXT_LENGTH=1024` to match vLLM's settings.

Both engines were benchmarked in the same evening with identical client settings (no `ignore_eos`, `max_tokens` 128). Every response on both sides still reached 128 tokens.

| Concurrency | vLLM output tok/s | Ollama output tok/s | vLLM median TTFT | Ollama median TTFT |
|---|---|---|---|---|
| 1 | 97.4 | ~40 | 51 ms | 163 ms |
| 2 | 146.2 | ~40 | 91 ms | 3,270 ms |
| 4 | 232.3 | ~40 | 143 ms | 9,591 ms |
| 8 | 364.4 | ~40 | 207 ms | 22,294 ms |

- **Ollama's throughput stays flat at ~40 tok/s.** Its TPOT is a constant 24.2 ms at every level, and TTFT grows roughly linearly with concurrency. This is the pattern of requests being served one at a time, with the rest waiting in a queue.
- **The cause is in Ollama's log**, not in its configuration: `model architecture does not currently support parallel requests architecture=qwen35`. Ollama ignored `OLLAMA_NUM_PARALLEL=8` and loaded the model with a single slot (`Parallel:1`), so this hybrid architecture is served serially.
- **At concurrency 8, vLLM delivers about 9× Ollama's throughput** (364 vs. ~40 tok/s), with TTFT of 0.2 s vs. 22 s. The gap is far larger than the 5–10% run-to-run noise. The vLLM numbers are within 4% of the earlier `ignore_eos` run (350 tok/s at concurrency 8), so the result is reproducible.
- **vLLM is also faster for a single request:** TPOT 9.9 ms vs. 24.2 ms (2.4×). This difference is in the engines themselves (MLX on Metal vs. llama.cpp), not in batching.

**Caveats:**

- Ollama did not apply a chat template to this model (6 prompt tokens vs. 18 on vLLM). The prompts were short, so prefill cost is negligible on both sides.
- Ollama's 493.6 MiB KV cache is for one 1,024-token slot, so memory use is not directly comparable.
- This result is specific to this model architecture. On a model that Ollama can serve in parallel, the gap would mainly reflect differences in batching and KV allocation, and would likely be smaller.

**Takeaway:** for a single user, either engine works. For a multi-user service, continuous batching decides throughput, and whether an engine supports it for a given model architecture has to be checked in its logs, not assumed from its settings.

## Gateway

`gateway.py` is a FastAPI service in front of vLLM (port 8080 → 8000). vLLM is optimized for throughput but has no notion of users, so the gateway adds what a multi-user service needs:

| Feature | How | On rejection |
|---|---|---|
| API-key auth | `Authorization: Bearer <key>`; metrics are labeled by key name, never by the key itself | 401 |
| Per-key token rate limit | Token bucket in tokens per minute. Each request reserves an estimate (prompt length / 4 + `max_tokens`), then the reservation is reconciled with the actual `usage` returned by vLLM | 429 + `Retry-After` |
| Global concurrency cap | At most 8 requests in flight to vLLM (the measured optimum), plus a bounded queue of 16; beyond that, requests are shed | 503 + `Retry-After` |
| Routing | `model` name → upstream URL, from `gateway_config.json` | 404 |
| Metering and metrics | Requests and tokens per key, rejections by reason, end-to-end latency and TTFT histograms at `/metrics`; each caller can query its own usage at `/v1/usage` | — |

Streaming responses are relayed chunk by chunk. The gateway always asks vLLM for a final usage chunk so it can meter streamed requests, and drops that chunk if the client did not request it. If a client disconnects mid-stream, the gateway closes the upstream connection, so vLLM stops generating, and frees the concurrency slot immediately.

### Overhead

| Concurrency | Direct to vLLM | Through the gateway |
|---|---|---|
| 1 | 97.4 tok/s, TTFT 51 ms | 94.5 tok/s, TTFT 55 ms |
| 8 | 364.4 tok/s, TTFT 207 ms | 358.0 tok/s, TTFT 218 ms |

The gateway costs a few milliseconds of TTFT; the throughput difference is within run-to-run noise.

### Behavior under overload

At concurrency 32 (128 requests), well above the cap of 8 running + 16 queued:

- **vLLM never saw more than 8 requests** (`num_requests_running` peaked at 8, `num_requests_waiting` stayed at 0). All queueing moved into the gateway.
- **Throughput held at 357 tok/s**, the same as at concurrency 8. Without the gateway, raising `--max-num-seqs` to 16 dropped throughput to 256 tok/s at concurrency 16 (see above). The gateway keeps the engine at its optimum no matter how much load arrives.
- **The cost is queueing delay and rejections.** Admitted requests waited behind up to two batches, so median TTFT rose to 5.9 s; requests arriving at a full queue were rejected with 503. `max_queue` is the knob that trades waiting time against rejection rate.
- The OpenAI SDK recognized the 503 as retryable and retried each rejected request twice by default (192 rejections at the gateway for 64 failed requests). `benchmark.py` disables SDK retries so failures are counted once.
- **A closed-loop benchmark shows the shedding mechanism, not a realistic rejection rate.** With retries disabled, a rejected client sends its next request immediately, so the rejected clients use up the request budget within milliseconds. In that run, exactly the first 24 requests (8 running + 16 queued) succeeded and 104 were rejected, while throughput stayed at 350 tok/s and TTFT p50/p99 was 3.0 s / 6.0 s (the second and third batch waiting their turn). Real clients back off using `Retry-After`.
- **Per-key rate limiting:** with a 600 tokens/minute limit, a second client was admitted for one request and then received 429 with `Retry-After: 8`, while the other key was unaffected.

## Monitoring

Prometheus scrapes `/metrics` from both vLLM (port 8000) and the gateway (port 8080) every 2 s, and a Grafana dashboard (`monitoring/grafana/dashboards/llm-serving.json`, loaded automatically through provisioning) shows the engine and the gateway side by side. Both run natively through Homebrew rather than in Docker, because Docker Desktop alone would take 1–2 GB of the 8 GB that vLLM's KV cache needs.

![Grafana dashboard during an overload test](monitoring/dashboard-overload.png)

*Concurrency 8, then 32, through the gateway, followed by a short run with the rate-limited key.*

What the overload run shows:

- **The engine stays at its optimum.** Batch size is capped at 8, vLLM's own queue stays at 0, KV usage tops out at about 80%, and throughput holds at about 340 tok/s.
- **Queueing and shedding happen in the gateway.** The gateway queue fills to 16, and 503s (`queue_full`) appear only while it is full.
- **The cost shows up as latency at the gateway, not in the engine.** TTFT measured at vLLM stays below 0.8 s, while TTFT measured at the gateway rises to 6–8 s, because it includes time spent waiting in the gateway queue. Comparing the two panels shows directly where the time goes.

| Panel | Query (simplified) |
|---|---|
| Output throughput | `rate(vllm:generation_tokens_total[10s])` |
| Requests in engine | `vllm:num_requests_running`, `vllm:num_requests_waiting` |
| KV cache usage | `vllm:kv_cache_usage_perc` |
| TTFT / TPOT / E2E (vLLM) | `histogram_quantile(0.5 / 0.99, ...)` on vLLM's latency histograms |
| Gateway concurrency | `gateway_inflight_requests`, `gateway_queue_depth` |
| Requests by status, rejections by reason | `rate(gateway_requests_total[10s])`, `rate(gateway_rejected_total[10s])` |
| Tokens per key | `rate(gateway_tokens_total[10s])` by key and type |
| TTFT / E2E through the gateway | `histogram_quantile(...)` on the gateway's histograms |

To run it:

```bash
brew install prometheus grafana

prometheus --config.file=monitoring/prometheus.yml \
  --storage.tsdb.path=monitoring/prom-data --web.listen-address=127.0.0.1:9090

GF_PATHS_PROVISIONING=$PWD/monitoring/grafana/provisioning \
GF_DASHBOARDS_DIR=$PWD/monitoring/grafana/dashboards \
GF_PATHS_DATA=$PWD/monitoring/grafana-data GF_SERVER_HTTP_ADDR=127.0.0.1 \
GF_AUTH_ANONYMOUS_ENABLED=true GF_AUTH_ANONYMOUS_ORG_ROLE=Admin GF_AUTH_DISABLE_LOGIN_FORM=true \
grafana server --homepath "$(brew --prefix grafana)/share/grafana"
# dashboard: http://127.0.0.1:3000/d/llm-serving
```

Anonymous admin access is only acceptable because every service listens on 127.0.0.1.

## Observations

- **Quality trade-off:** the 0.8B 4-bit model answers fluently but is often wrong (it described "prefill vs decode" as ZIP, database and pip concepts). Fitting the service into 8 GB meant trading answer quality for memory. This project measures serving performance, not model quality.

## Roadmap

- Tune `max_queue` (e.g. 8 vs. 16) to trade queueing delay against rejection rate
- Store API keys as hashes instead of plaintext in the config file
- Alerts on queue depth and rejection rate
- Repeat the Ollama comparison on a model architecture that Ollama can serve in parallel, to isolate the effect of continuous batching
- Confirm the batch-size step between 8 and 9 sequences in vllm-metal's decode path
