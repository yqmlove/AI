"""
Ask questions

question -> retrieve the most relevant chunks (vector search + BM25, reranked) -> build the prompt
-> generate the answer with vLLM through the gateway. Each stage is timed.

Usage
  python rag.py "How do I add a gateway to AWS IoT Core for LoRaWAN?"
  python rag.py "..." --show-context            # also print the retrieved text
  python rag.py "..." --retrieve-only           # retrieve only, without calling the LLM
  Defaults = the best configuration from the experiments: hybrid retrieval -> rerank 10 candidates -> top 3 -> prompt v2
"""

import argparse
import json
import os
import re
import time

import chromadb
from fastembed import TextEmbedding
from openai import OpenAI
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"     # cross-encoder, about 90 MB
COLLECTION = "iotwireless"
LLM_MODEL = "mlx-community/Qwen3.5-0.8B-MLX-4bit"
REFUSAL_TEXT = "I don't know based on the documentation."
STOPWORDS = set("a an the of to in on for and or is are be can do does how what which when where why with "
                "by from at as it its this that you your i my me we our use using".split())


def tokenize(text):
    """Tokenizer for BM25: lowercase, split on non-alphanumerics, drop common stopwords.
    Technical terms such as us915 and fport stay intact."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]

PROMPTS = {
    # v1: first version. The 0.8B model often answered only "[1]", or appended "I don't know" to a correct answer
    "v1": (
        "You answer questions about AWS IoT Core for LoRaWAN using only the numbered context passages. "
        "Cite the passages you used like [1] or [2]. "
        "If the context does not contain the answer, say \"I don't know based on the documentation.\" "
        "Be concise."
    ),
    # v2: numbered rules; answer and citations separated; refuse only when nothing matches
    "v2": (
        "You are an assistant for AWS IoT Core for LoRaWAN. Answer the question using the numbered context passages.\n"
        "Rules:\n"
        "1. Answer in one to three complete sentences. Include the specific values from the passages, "
        "such as numbers, versions and names.\n"
        "2. After the answer, add one line that starts with \"Sources:\" and lists the passage numbers you used, "
        "for example: Sources: [1] [3]\n"
        "3. Only if none of the passages contains the answer, reply with exactly this sentence and nothing else: "
        "I don't know based on the documentation."
    ),
}


class RAG:
    def __init__(self, db="chroma",
                 base_url=os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8080/v1"),
                 api_key=os.environ.get("RAG_API_KEY", "dev-key-alice"), prompt="v2",
                 retrieval="hybrid", abstain_distance=None, chunks="data/chunks.jsonl",
                 rerank=False, rerank_candidates=20, abstain_score=None):
        self.system_prompt = PROMPTS[prompt]
        self.retrieval = retrieval                  # dense | bm25 | hybrid
        self.abstain_distance = abstain_distance    # refuse without the LLM if the closest chunk is farther than this
        self.abstain_score = abstain_score          # refuse without the LLM if the best rerank score is below this
        self.rerank_candidates = rerank_candidates
        self.reranker = None
        if rerank:
            # A cross-encoder reads question and chunk together and scores relevance
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self.reranker = TextCrossEncoder(RERANK_MODEL)
        # BM25 index built in memory at startup (a fraction of a second for ~800 chunks)
        self.chunks = [json.loads(l) for l in open(chunks)]
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.embedder = TextEmbedding(EMBED_MODEL)
        self.col = chromadb.PersistentClient(path=db).get_collection(COLLECTION)
        self.llm = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=0)

    def _dense(self, question, n):
        # For bge-small-en-v1.5, fastembed embeds queries and passages the same way (the query prefix is optional)
        qvec = next(iter(self.embedder.query_embed([question]))).tolist()
        res = self.col.query(query_embeddings=[qvec], n_results=n)
        return list(zip(res["ids"][0], res["distances"][0]))

    def _bm25(self, question, n):
        scores = self.bm25.get_scores(tokenize(question))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return [(self.chunks[i]["id"], float(scores[i])) for i in top]

    def retrieve(self, question, k=4):
        """Return k chunks and timings. Hybrid = vector search + BM25, merged with Reciprocal Rank
        Fusion: each chunk scores sum(1 / (60 + its rank in each list)), then optionally reranked."""
        t0 = time.perf_counter()
        n = max(20, k, self.rerank_candidates if self.reranker else 0)
        dense = self._dense(question, n) if self.retrieval in ("dense", "hybrid") else []
        t1 = time.perf_counter()
        sparse = self._bm25(question, n) if self.retrieval in ("bm25", "hybrid") else []
        t2 = time.perf_counter()

        dist = dict(dense)
        if self.retrieval == "dense":
            ranked = [cid for cid, _ in dense]
        elif self.retrieval == "bm25":
            ranked = [cid for cid, _ in sparse]
        else:
            fused = {}
            for ranking in (dense, sparse):
                for r, (cid, _) in enumerate(ranking):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + r + 1)
            ranked = sorted(fused, key=lambda c: -fused[c])

        rerank_ms, top_score, scores = 0.0, None, {}
        if self.reranker:
            t3 = time.perf_counter()
            cands = ranked[:self.rerank_candidates]
            vals = list(self.reranker.rerank(question, [self.by_id[c]["text"] for c in cands]))
            scores = dict(zip(cands, vals))
            ranked = sorted(cands, key=lambda c: -scores[c])
            top_score = float(max(vals)) if vals else None
            rerank_ms = (time.perf_counter() - t3) * 1000

        hits = []
        for cid in ranked[:k]:
            c = self.by_id[cid]
            hits.append({"id": cid, "text": c["text"], "section": c["section"], "page": c["page"],
                         "distance": round(dist[cid], 4) if cid in dist else None,
                         "score": round(float(scores[cid]), 3) if cid in scores else None})
        # distance of the closest chunk by embedding, used to detect out-of-scope questions
        top_distance = dense[0][1] if dense else None
        return hits, {"embed_search_ms": (t1 - t0) * 1000, "bm25_ms": (t2 - t1) * 1000,
                      "rerank_ms": rerank_ms, "top_distance": top_distance, "top_score": top_score}

    def build_messages(self, question, hits):
        context = "\n\n".join(f"[{n}] {h['text']}" for n, h in enumerate(hits, 1))
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]

    def answer(self, question, k=4, max_tokens=256, on_token=None):
        """Return the answer, retrieved chunks and per-stage timings. on_token prints tokens as they arrive."""
        t0 = time.perf_counter()
        hits, timing = self.retrieve(question, k)
        too_far = (self.abstain_distance is not None and timing["top_distance"] is not None
                   and timing["top_distance"] > self.abstain_distance)
        too_weak = (self.abstain_score is not None and timing["top_score"] is not None
                    and timing["top_score"] < self.abstain_score)
        if too_far or too_weak:
            # Nothing close enough in the docs: refuse without calling the LLM
            t_end = time.perf_counter()
            timing.update({"llm_ttft_ms": 0.0, "llm_total_ms": 0.0, "total_ms": (t_end - t0) * 1000,
                           "prompt_tokens": 0, "completion_tokens": 0, "abstained": True})
            if on_token:
                on_token(REFUSAL_TEXT)
            return {"question": question, "answer": REFUSAL_TEXT, "hits": hits, "timing": timing}
        messages = self.build_messages(question, hits)

        t_req = time.perf_counter()
        stream = self.llm.chat.completions.create(
            model=LLM_MODEL, messages=messages, max_tokens=max_tokens, temperature=0,
            stream=True, stream_options={"include_usage": True},
            # turn off Qwen's thinking mode so it answers directly
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        text, ttft, usage = "", None, None
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - t_req
                piece = chunk.choices[0].delta.content
                text += piece
                if on_token:
                    on_token(piece)
        t_end = time.perf_counter()

        timing.update({
            "llm_ttft_ms": (ttft or 0) * 1000,
            "llm_total_ms": (t_end - t_req) * 1000,
            "total_ms": (t_end - t0) * 1000,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "abstained": False,
        })
        return {"question": question, "answer": text.strip(), "hits": hits, "timing": timing}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=3, help="chunks passed to the LLM")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--show-context", action="store_true")
    ap.add_argument("--retrieve-only", action="store_true")
    ap.add_argument("--prompt", default="v2", choices=sorted(PROMPTS))
    ap.add_argument("--retrieval", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--abstain-distance", type=float, default=None,
                    help="refuse when the closest chunk is farther than this")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false",
                    help="disable cross-encoder reranking (on by default)")
    ap.add_argument("--rerank-candidates", type=int, default=10, help="candidates passed to the reranker")
    ap.add_argument("--abstain-score", type=float, default=None,
                    help="refuse when the best rerank score is below this")
    args = ap.parse_args()

    rag = RAG(prompt=args.prompt, retrieval=args.retrieval, abstain_distance=args.abstain_distance,
              rerank=args.rerank, rerank_candidates=args.rerank_candidates, abstain_score=args.abstain_score)
    if args.retrieve_only:
        hits, timing = rag.retrieve(args.question, args.k)
        for n, h in enumerate(hits, 1):
            print(f"[{n}] p.{h['page']}  dist={h['distance']}  score={h['score']}  {h['section']}")
            if args.show_context:
                print("    " + h["text"].replace("\n", "\n    ")[:1200] + "\n")
        print(f"\nVector search {timing['embed_search_ms']:.0f} ms, BM25 {timing['bm25_ms']:.0f} ms, "
              f"rerank {timing['rerank_ms']:.0f} ms, top distance {timing['top_distance']}, top score {timing['top_score']}")
        return

    print("Answer:\n")
    r = rag.answer(args.question, args.k, args.max_tokens,
                   on_token=lambda s: print(s, end="", flush=True))
    print("\n\nSources:")
    for n, h in enumerate(r["hits"], 1):
        print(f"  [{n}] p.{h['page']}  {h['section']}  (dist={h['distance']})")
        if args.show_context:
            print("      " + h["text"].replace("\n", "\n      ")[:1200] + "\n")
    t = r["timing"]
    print(f"\nTiming: vector search {t['embed_search_ms']:.0f} ms | BM25 {t['bm25_ms']:.0f} ms | "
          f"rerank {t['rerank_ms']:.0f} ms | "
          f"LLM TTFT {t['llm_ttft_ms']:.0f} ms | LLM total {t['llm_total_ms']:.0f} ms | "
          f"end to end {t['total_ms']:.0f} ms")
    print(f"tokens: prompt {t['prompt_tokens']}, completion {t['completion_tokens']}")


if __name__ == "__main__":
    main()
