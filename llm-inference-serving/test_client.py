"""
Call your own vLLM server with the OpenAI SDK and measure time to first token (TTFT).

First start vllm-metal in another terminal:
    vllm serve mlx-community/Qwen3.5-0.8B-MLX-4bit --host 127.0.0.1 \
        --kv-cache-memory-bytes 268435456 --max-model-len 1024 --max-num-seqs 4

Then run:
    conda activate lolo_ai      # openai is already installed in this environment
    python test_client.py
"""

import time

from openai import OpenAI

MODEL = "mlx-community/Qwen3.5-0.8B-MLX-4bit"

# vLLM does not check the API key, so any value works
# vLLM does not check the API key; any value works
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

prompt = "请用三句话解释 prefill 和 decode 的区别。"

start = time.perf_counter()
first_token_time = None
num_chunks = 0

stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": prompt}],
    max_tokens=200,
    stream=True,
)

for chunk in stream:
    if not chunk.choices:
        continue
    text = chunk.choices[0].delta.content
    if not text:
        continue
    if first_token_time is None:
        first_token_time = time.perf_counter()
    num_chunks += 1
    print(text, end="", flush=True)

end = time.perf_counter()
print("\n")

if first_token_time is None:
    print("No output received")
else:
    ttft = first_token_time - start
    total = end - start
    print(f"TTFT (time to first token): {ttft * 1000:.0f} ms")
    print(f"Total time: {total * 1000:.0f} ms")
    if num_chunks > 1:
        # Each streamed chunk is usually one token, so this is an approximation
        # Each streamed chunk is usually one token, so this is an approximation
        tpot = (end - first_token_time) / (num_chunks - 1)
        print(f"Approx. TPOT (time per output token): {tpot * 1000:.1f} ms")
