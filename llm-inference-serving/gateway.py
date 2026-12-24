"""
LLM gateway in front of vLLM

Features
  1. API key auth (Authorization: Bearer <key>)
  2. Per-key token rate limit (tokens per minute, token bucket)
  3. Global concurrency cap (= measured optimum 8) + bounded queue
  4. Routing by model name to an upstream server
  5. Token metering per key (from the upstream's usage field)
  6. Prometheus metrics at /metrics

Run
  uvicorn gateway:app --host 127.0.0.1 --port 8080

Config
  gateway_config.json (or set GATEWAY_CONFIG=/path/to/file.json)
"""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)

# ---------------------------------------------------------------- config

CONFIG_PATH = os.environ.get("GATEWAY_CONFIG", "gateway_config.json")
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

MAX_CONCURRENCY = CONFIG.get("max_concurrency", 8)
MAX_QUEUE = CONFIG.get("max_queue", 16)
QUEUE_TIMEOUT_S = CONFIG.get("queue_timeout_s", 30)
DEFAULT_MAX_TOKENS = CONFIG.get("default_max_tokens", 128)
ROUTES = CONFIG["routes"]          # model name -> upstream base URL
KEYS = CONFIG["keys"]              # api key -> {"name": ..., "tokens_per_minute": ...}

# ---------------------------------------------------------------- metrics
# Labels use the key's name (for example alice), never the key itself,
# so that secrets never end up in the monitoring system.

REQUESTS = Counter("gateway_requests_total", "Requests by key, model and status",
                   ["key", "model", "status"])
REJECTED = Counter("gateway_rejected_total", "Requests rejected by the gateway", ["reason"])
TOKENS = Counter("gateway_tokens_total", "Tokens metered per key", ["key", "type"])
INFLIGHT = Gauge("gateway_inflight_requests", "Requests currently sent to the upstream")
QUEUE_DEPTH = Gauge("gateway_queue_depth", "Requests waiting for a concurrency slot")
LATENCY = Histogram("gateway_request_seconds", "End-to-end latency through the gateway",
                    ["model"], buckets=[0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64])
TTFT = Histogram("gateway_ttft_seconds", "Time to first token through the gateway",
                 ["model"], buckets=[0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32])


# ---------------------------------------------------------------- rate limiting

class TokenBucket:
    """Token bucket: capacity = tokens per minute, refilled continuously."""

    def __init__(self, tokens_per_minute):
        self.capacity = tokens_per_minute
        self.tokens = float(tokens_per_minute)
        self.rate = tokens_per_minute / 60.0       # tokens per second
        self.last = time.monotonic()

    def _refill(self):
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now

    def try_take(self, n):
        """Take n tokens if available and return (True, 0); otherwise return (False, seconds to wait)."""
        self._refill()
        if self.tokens >= n:
            self.tokens -= n
            return True, 0.0
        return False, (n - self.tokens) / self.rate

    def adjust(self, delta):
        """Reconcile after the request with actual usage.
        delta > 0 charges extra (the bucket may go negative); delta < 0 refunds."""
        self._refill()
        self.tokens = min(self.capacity, self.tokens - delta)


class ConcurrencyLimiter:
    """Global concurrency cap with a bounded queue.
    When the queue is full, reject with 503 instead of letting requests pile up."""

    def __init__(self, limit, max_queue):
        self.sem = asyncio.Semaphore(limit)
        self.max_queue = max_queue
        self.waiting = 0

    async def acquire(self, timeout):
        if self.sem.locked() and self.waiting >= self.max_queue:
            raise QueueFull()
        self.waiting += 1
        QUEUE_DEPTH.set(self.waiting)
        try:
            await asyncio.wait_for(self.sem.acquire(), timeout)   # raises TimeoutError on timeout
        finally:
            self.waiting -= 1
            QUEUE_DEPTH.set(self.waiting)
        INFLIGHT.inc()

    def release(self):
        INFLIGHT.dec()
        self.sem.release()


class QueueFull(Exception):
    pass


# ---------------------------------------------------------------- state

buckets = {key: TokenBucket(info["tokens_per_minute"]) for key, info in KEYS.items()}
usage = {info["name"]: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
         for info in KEYS.values()}
limiter = None          # created inside the event loop
http = None


@asynccontextmanager
async def lifespan(app):
    global limiter, http
    limiter = ConcurrencyLimiter(MAX_CONCURRENCY, MAX_QUEUE)
    http = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0))
    yield
    await http.aclose()


app = FastAPI(title="LLM gateway", lifespan=lifespan)


# ---------------------------------------------------------------- helpers

def error(status, message, err_type, headers=None):
    """Return errors in OpenAI's format,
    so the OpenAI SDK raises the right exception."""
    return JSONResponse(status_code=status, headers=headers,
                        content={"error": {"message": message, "type": err_type}})


def authenticate(request):
    """Return (key, name), or (None, None) if authentication fails."""
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None, None
    key = auth[7:].strip()
    if key not in KEYS:
        return None, None
    return key, KEYS[key]["name"]


def estimate_tokens(body):
    """Estimate the tokens a request will use before sending it: about 1 token per 4 prompt
    characters, plus max_tokens. The estimate is reconciled with the real usage afterwards."""
    chars = 0
    for m in body.get("messages", []):
        content = m.get("content", "")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):          # multi-part content
            chars += sum(len(p.get("text", "")) for p in content if isinstance(p, dict))
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or DEFAULT_MAX_TOKENS
    return chars // 4 + 1 + max_tokens


def record_usage(key, name, reserved, u):
    """Meter the actual usage and adjust the token bucket. u is None when no usage was
    received (for example, the client disconnected); the estimate is then kept, not refunded."""
    if u is None:
        return
    prompt = u.get("prompt_tokens", 0)
    completion = u.get("completion_tokens", 0)
    TOKENS.labels(name, "prompt").inc(prompt)
    TOKENS.labels(name, "completion").inc(completion)
    usage[name]["prompt_tokens"] += prompt
    usage[name]["completion_tokens"] += completion
    buckets[key].adjust(prompt + completion - reserved)


# ---------------------------------------------------------------- endpoints

@app.get("/healthz")
async def healthz():
    return {"status": "ok", "inflight": MAX_CONCURRENCY - limiter.sem._value,
            "queued": limiter.waiting}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models")
async def models(request: Request):
    key, _ = authenticate(request)
    if key is None:
        return error(401, "Invalid or missing API key", "authentication_error")
    return {"object": "list",
            "data": [{"id": m, "object": "model", "owned_by": "gateway"} for m in ROUTES]}


@app.get("/v1/usage")
async def my_usage(request: Request):
    """The caller's own usage and remaining quota."""
    key, name = authenticate(request)
    if key is None:
        return error(401, "Invalid or missing API key", "authentication_error")
    b = buckets[key]
    b._refill()
    return {"key": name, **usage[name],
            "tokens_per_minute": b.capacity, "tokens_available_now": int(max(b.tokens, 0))}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    start = time.monotonic()

    # 1. auth
    key, name = authenticate(request)
    if key is None:
        REJECTED.labels("auth").inc()
        return error(401, "Invalid or missing API key", "authentication_error")

    body = await request.json()
    model = body.get("model", "")

    # 2. routing
    upstream = ROUTES.get(model)
    if upstream is None:
        REJECTED.labels("unknown_model").inc()
        return error(404, f"Model '{model}' is not served by this gateway", "invalid_request_error")

    # 3. token rate limit: reserve the estimate first
    reserved = estimate_tokens(body)
    if reserved > buckets[key].capacity:
        REJECTED.labels("too_large").inc()
        return error(400, f"Request needs ~{reserved} tokens, above this key's "
                          f"limit of {buckets[key].capacity} per minute", "invalid_request_error")
    ok, wait_s = buckets[key].try_take(reserved)
    if not ok:
        REJECTED.labels("rate_limit").inc()
        REQUESTS.labels(name, model, "429").inc()
        return error(429, f"Token rate limit exceeded for '{name}', retry in {wait_s:.1f}s",
                     "rate_limit_error", headers={"Retry-After": str(int(wait_s) + 1)})

    # 4. concurrency cap: wait for a free slot
    try:
        await limiter.acquire(QUEUE_TIMEOUT_S)
    except (QueueFull, asyncio.TimeoutError) as e:
        buckets[key].adjust(-reserved)                     # never executed, so refund the reservation
        reason = "queue_full" if isinstance(e, QueueFull) else "queue_timeout"
        REJECTED.labels(reason).inc()
        REQUESTS.labels(name, model, "503").inc()
        return error(503, f"Server busy ({reason}), please retry", "server_busy",
                     headers={"Retry-After": "1"})

    usage[name]["requests"] += 1
    url = upstream.rstrip("/") + "/v1/chat/completions"
    stream = bool(body.get("stream"))

    # 5. forward
    if not stream:
        try:
            resp = await http.post(url, json=body)
        except httpx.HTTPError as e:
            limiter.release()
            buckets[key].adjust(-reserved)
            REQUESTS.labels(name, model, "502").inc()
            return error(502, f"Upstream error: {type(e).__name__}", "upstream_error")
        limiter.release()
        try:
            data = resp.json()
        except ValueError:
            data = {"error": {"message": resp.text[:500], "type": "upstream_error"}}
        record_usage(key, name, reserved, data.get("usage") if resp.status_code == 200 else {})
        REQUESTS.labels(name, model, str(resp.status_code)).inc()
        LATENCY.labels(model).observe(time.monotonic() - start)
        return JSONResponse(status_code=resp.status_code, content=data)

    # Streaming: ask the upstream for a final usage chunk so we can meter tokens.
    client_wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}

    try:
        req = http.build_request("POST", url, json=body)
        resp = await http.send(req, stream=True)
    except httpx.HTTPError as e:
        limiter.release()
        buckets[key].adjust(-reserved)
        REQUESTS.labels(name, model, "502").inc()
        return error(502, f"Upstream error: {type(e).__name__}", "upstream_error")

    if resp.status_code != 200:
        content = await resp.aread()
        await resp.aclose()
        limiter.release()
        buckets[key].adjust(-reserved)
        REQUESTS.labels(name, model, str(resp.status_code)).inc()
        return Response(status_code=resp.status_code, content=content,
                        media_type=resp.headers.get("content-type"))

    async def relay():
        final_usage = None
        first_token = False
        status = "200"
        try:
            async for line in resp.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    try:
                        chunk = json.loads(line[6:])
                    except ValueError:
                        chunk = {}
                    if chunk.get("usage"):
                        final_usage = chunk["usage"]
                        # The client did not ask for usage, so drop this usage-only chunk
                        if not client_wants_usage and not chunk.get("choices"):
                            continue
                    if not first_token and chunk.get("choices"):
                        first_token = True
                        TTFT.labels(model).observe(time.monotonic() - start)
                yield line + "\n"
        except (asyncio.CancelledError, GeneratorExit):
            status = "client_closed"       # client disconnected
            raise
        finally:
            # Always close the upstream stream (vLLM stops generating) and free the slot.
            await resp.aclose()
            limiter.release()
            record_usage(key, name, reserved, final_usage)
            REQUESTS.labels(name, model, status).inc()
            LATENCY.labels(model).observe(time.monotonic() - start)

    return StreamingResponse(relay(), media_type="text/event-stream")
