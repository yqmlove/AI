# RAG over AWS IoT Core for LoRaWAN Documentation

A retrieval-augmented question-answering system over the AWS IoT Wireless Developer Guide, built on top of the [LLM inference service](../llm-inference-serving/README.md) in this repository. Questions are answered by a 0.8B model running locally on vLLM, through the same gateway, and every change to the pipeline was measured against a 32-question evaluation set.

**Final configuration: hybrid retrieval (BM25 + vectors) → cross-encoder reranking of 10 candidates → top 3 chunks → prompt v2. Answer accuracy 86% (vs. 41% for the first version), end-to-end latency 1.25 s at P50.**

## Architecture

![RAG architecture](docs/architecture.svg)

| Component | Choice | Why |
|---|---|---|
| Corpus | AWS IoT Wireless Developer Guide PDF (410 pages), excluding the Amazon Sidewalk chapter | Official documentation in a domain where I can judge answers myself |
| Chunking | Split by the PDF's own outline (454 sections), then ~1,000-character chunks with 150-character overlap; each chunk starts with its section path, e.g. `Connecting gateways … > Add a gateway using the console` | Chunks never mix sections, and headings become searchable text. 789 chunks in total |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dims) via fastembed | Runs locally on CPU (quantized ONNX, ~67 MB), no API account, documents never leave the machine |
| Vector store | Chroma, cosine distance | Embedded, no server to run |
| Keyword search | BM25 (rank_bm25), built in memory at startup | Technical docs are full of exact terms (FPort, AddGWMetaData, US915) |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder (~90 MB) | Scores question and chunk together, which is more accurate than comparing two separate embeddings |
| Generation | Qwen3.5-0.8B (4-bit) on vLLM, through the gateway | Reuses the serving stack from the main project, including auth, rate limiting and metrics |

## Evaluation method

`eval/eval_set.jsonl` holds 32 questions: 29 answerable from the guide (gateways, devices, downlinks, FUOTA and multicast, positioning, monitoring, networking) and 3 out-of-scope questions (Zigbee, SageMaker, Thread) whose correct answer is "I don't know". Each question lists the sections where the answer lives and the key facts an answer must contain; I checked that every answer exists in the guide.

- **Retrieval hit@k:** a retrieved chunk counts only if it is in an expected section *and* contains all key facts, so a chunk from the right chapter that lacks the answer does not count.
- **Answer accuracy:** the answer contains every key fact (alternative wordings allowed) and does not refuse. For out-of-scope questions, refusing is the correct answer.
- **Accuracy when retrieved:** accuracy on the questions where the answer was in the context. This separates retrieval errors from generation errors.
- **Latency:** each stage timed separately, P50 and P95 over all questions, one request at a time.

## Experiments

| # | Configuration | hit@1 | hit@k | Answer accuracy | When retrieved | Refused out-of-scope | TTFT P50 | End-to-end P50 |
|---|---|---|---|---|---|---|---|---|
| 1 | Vector, prompt v1, k=4 | 69% | 86% | 41% | 48% | 3 / 3 | 715 ms | 1,015 ms |
| 2 | Vector, prompt v2, k=4 | 69% | 86% | 79% | 88% | 1 / 3 | 760 ms | 1,188 ms |
| 3 | Hybrid, v2, k=4 | 72% | 90% | 76% | 81% | 1 / 3 | 745 ms | 1,213 ms |
| 4 | Hybrid + rerank 20, v2, k=4 | 83% | 100% | 86% | 86% | 1 / 3 | 758 ms | 1,715 ms |
| 5 | Hybrid + rerank 20, v2, k=3 | 83% | 97% | 86% | 86% | 1 / 3 | 576 ms | 1,474 ms |
| 6 | Hybrid + rerank 20, v2, k=2 | 83% | 93% | 76% | 78% | 1 / 3 | 446 ms | 1,350 ms |
| **7** | **Hybrid + rerank 10, v2, k=3** | **83%** | **97%** | **86%** | **86%** | **1 / 3** | **581 ms** | **1,254 ms** |

Retrieval alone, without generation:

| Retrieval | hit@1 | hit@4 | hit@10 | MRR |
|---|---|---|---|---|
| Vector (bge-small) | 69% | 86% | 97% | 0.78 |
| BM25 | 83% | 90% | 90% | 0.86 |
| Hybrid (RRF) | 72% | 90% | 97% | 0.80 |
| Hybrid + rerank 20 | 83% | 100% | 100% | 0.90 |

With 29 answerable questions, one question is worth 3.4 points, so differences below about 7 points are not treated as real. Runs 5 and 7 both score 86% but miss different questions: at temperature 0 the model still answers differently when the second and third chunks change.

## What I learned

**1. For a small model, the prompt mattered more than retrieval (41% → 79%).** The first prompt said "Cite the passages you used like [1]". The 0.8B model often answered with just `[1]`, or added "I don't know" after a correct answer. Prompt v2 splits the instructions into numbered rules: answer in one to three sentences with the specific values, put sources on a separate last line, and refuse only when no passage contains the answer. Citations went from 69% to 100% of answers.

**2. BM25 beats vector search on this corpus, and the two fail on different questions.** Users ask with the same exact terms the documentation uses, so keyword matching ranks the right chunk first more often (hit@1 83% vs. 69%). Vector search catches paraphrased questions that BM25 misses ("What is the format of a DevEUI?"). Plain RRF fusion kept both kinds of hits (hit@10 97%) but lowered BM25's hit@1, because it weighs both rankings equally.

**3. Reranking fixed the ordering.** The cross-encoder put the right chunk in the top 4 for every question (hit@4 100%) and raised answer accuracy from 76% to 86%. It costs CPU time: 486 ms for 20 candidates, 251 ms for 10, with no loss in accuracy.

**4. RAG moves the inference cost to prefill, so k is a latency knob.** Without retrieval, a short prompt had a TTFT of about 50 ms; with retrieved context the prompt grows to 600–1,000 tokens and TTFT to 450–760 ms. Going from 4 chunks to 3 cut TTFT by 24% with the same accuracy; going to 2 dropped the answer out of the context for two questions and accuracy fell to 76%. **k=3 is the balance point.**

**5. The model's refusals could not be fixed with a threshold.** The closest-chunk vector distance was 0.07–0.34 for answerable questions and 0.17–0.31 for out-of-scope ones; the best rerank score was 0.03–9.48 vs. 0.04–5.42. The ranges overlap, so no threshold separates them. The out-of-scope questions mention "LoRaWAN" and "AWS IoT Wireless", and both general-purpose models treat them as relevant. In the final configuration the model refuses only 1 of 3 out-of-scope questions; the other two get made-up answers built from unrelated passages.

**6. The evaluation script needed calibration too.** Two answers were scored wrong although they were right: one used "static keys" without the word "join", and one refused with "None of the provided context passages contain the answer", which the refusal check did not recognize. Both checks were fixed and every run in the table above is scored with the corrected checks.

## Latency breakdown (final configuration)

| Stage | P50 | P95 | Share of end-to-end |
|---|---|---|---|
| Vector search (embed question + Chroma) | 8 ms | 10 ms | 1% |
| BM25 | 1 ms | 2 ms | <1% |
| Rerank 10 candidates (CPU) | 251 ms | 297 ms | 20% |
| LLM time to first token | 581 ms | 690 ms | 46% |
| LLM total (TTFT + ~44 output tokens) | 1,020 ms | 1,405 ms | 81% |
| **End to end** | **1,254 ms** | **1,630 ms** | |

Average prompt: 805 tokens. Retrieval is effectively free; generation and reranking dominate.

## Remaining errors

All 4 wrong answers in the final configuration had the right chunk in the context; they are limits of the 0.8B model:

| Question | What went wrong |
|---|---|
| us915-channels | Mentioned the 8 subbands but left out the 64 + 8 uplink channels |
| addgwmetadata | Pointed to the right page without naming the setting |
| fuota-fragment-size | Named the neighboring parameter (fragment interval) instead of fragment size |
| privatelink | Answered from a nearby passage about public networks |

A larger model would likely fix these and the out-of-scope refusals, but it does not fit in 8 GB alongside the KV cache.

## Running it

```bash
pip install chromadb fastembed pypdf rank_bm25

# corpus
mkdir -p data
curl -L -o data/iotwireless-dg.pdf \
  https://docs.aws.amazon.com/pdfs/iot-wireless/latest/developerguide/iotwireless-dg.pdf

# index (downloads the embedding model on first run)
python ingest.py

# vLLM needs a longer context for RAG prompts; start the gateway from ../llm-inference-serving as usual
vllm serve mlx-community/Qwen3.5-0.8B-MLX-4bit --host 127.0.0.1 \
  --kv-cache-memory-bytes 268435456 --max-model-len 2048 --max-num-seqs 8

# ask (defaults = final configuration)
python rag.py "How do I add a gateway to AWS IoT Core for LoRaWAN?" --show-context

# evaluate
python evaluate.py --retrieve-only --retrieval bm25
python evaluate.py --k 3 --rerank --rerank-candidates 10 --tag final
```

`--max-model-len 2048` keeps the same 256 MiB KV budget; each request may be longer, so fewer long requests fit at once.

| File | Purpose |
|---|---|
| `ingest.py` | PDF → sections → chunks → embeddings → Chroma; also writes `data/chunks.jsonl` for inspection |
| `rag.py` | Retrieval (vector, BM25, hybrid, rerank), prompts, generation through the gateway, per-stage timing |
| `evaluate.py` | Retrieval and answer metrics, latency percentiles; appends each run to `eval/results/summary.csv` |
| `eval/eval_set.jsonl` | The 32 questions with expected sections, key facts and reference answers |

## Next steps

- An out-of-scope check that works: a larger model as judge, or a small classifier trained on in-scope vs. out-of-scope questions
- Weighted RRF (more weight on BM25) to recover BM25's hit@1 without the reranker
- Expand the evaluation set with real questions from LoRaWAN deployments
- Measure retrieval and reranking under concurrent load through the gateway
