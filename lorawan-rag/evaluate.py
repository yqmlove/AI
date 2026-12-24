"""
Evaluate the RAG pipeline on eval/eval_set.jsonl

Retrieval
  A hit = a retrieved chunk that is in an expected section AND contains all key facts
  Metrics: hit@1, hit@3, hit@k (k = --k), MRR

Answers
  Correct = the answer contains every key fact (alternatives separated by |, any one counts)
  Out-of-scope questions: correct only if the answer says it doesn't know
  Also counted: refusals on answerable questions, and the share of answers with [n] citations

Latency
  vector search, BM25, rerank, LLM TTFT, LLM total, end to end; P50 / P95

Usage
  python evaluate.py --retrieve-only          # retrieval only, a few seconds
  python evaluate.py --k 3 --rerank --rerank-candidates 10 --tag final   # full run, ~32 questions x 1-2 s
"""

import argparse
import csv
import json
import os
import re
import statistics
import time

from rag import PROMPTS, RAG

REFUSAL = re.compile(r"don'?t know|do not know|not (contain|mention|cover|provide)|no information|"
                     r"cannot (find|answer)|isn'?t (covered|mentioned)|none of the .{0,40}(passages|context)", re.I)
CITATION = re.compile(r"\[\d+\]")


def has_facts(text, groups):
    t = text.lower()
    return all(any(alt.lower() in t for alt in g.split("|")) for g in groups)


def is_relevant(hit, q):
    in_section = any(s.lower() in hit["section"].lower() for s in q["expected_sections"])
    return in_section and has_facts(hit["text"], q["must_include"])


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval/eval_set.jsonl")
    ap.add_argument("--k", type=int, default=4, help="chunks passed to the LLM")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--retrieve-only", action="store_true")
    ap.add_argument("--prompt", default="v2", choices=sorted(PROMPTS))
    ap.add_argument("--retrieval", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--abstain-distance", type=float, default=None)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--rerank-candidates", type=int, default=20)
    ap.add_argument("--abstain-score", type=float, default=None)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.set)]
    rag = RAG(prompt=args.prompt, retrieval=args.retrieval, abstain_distance=args.abstain_distance,
              rerank=args.rerank, rerank_candidates=args.rerank_candidates, abstain_score=args.abstain_score)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    depth = max(10, args.k)

    for n, q in enumerate(qs, 1):
        in_scope = q["category"] != "out_of_scope"
        hits, rt = rag.retrieve(q["question"], depth)
        rank = next((i + 1 for i, h in enumerate(hits) if is_relevant(h, q)), None) if in_scope else None
        row = {"id": q["id"], "category": q["category"], "rank": rank, **rt}

        if not args.retrieve_only:
            r = rag.answer(q["question"], args.k, args.max_tokens)
            ans = r["answer"]
            refused = bool(REFUSAL.search(ans))
            correct = has_facts(ans, q["must_include"]) and not refused if in_scope else refused
            row.update({k: v for k, v in r["timing"].items()},
                       answer=ans, correct=correct, refused=refused,
                       cited=bool(CITATION.search(ans)))
            mark = "✓" if correct else "✗"
        else:
            mark = "-"
        rows.append(row)
        print(f"[{n:2d}/{len(qs)}] {mark} rank={rank if rank else '-':>2}  {q['id']}")

    # ---------------- summary
    ins = [r for r in rows if r["category"] != "out_of_scope"]
    oos = [r for r in rows if r["category"] == "out_of_scope"]
    hit = lambda k: sum(1 for r in ins if r["rank"] and r["rank"] <= k) / len(ins)
    summary = {
        "tag": args.tag, "prompt": args.prompt, "retrieval": args.retrieval,
        "abstain_distance": args.abstain_distance, "rerank": args.rerank,
        "rerank_candidates": args.rerank_candidates if args.rerank else None,
        "abstain_score": args.abstain_score, "k": args.k, "questions": len(rows),
        "hit@1": hit(1), "hit@3": hit(3), f"hit@{args.k}": hit(args.k), "hit@10": hit(10),
        "mrr": sum(1 / r["rank"] for r in ins if r["rank"]) / len(ins),
    }
    levels = sorted({1, 3, args.k, 10})
    print(f"\nRetrieval ({len(ins)} questions): " + "  ".join(f"hit@{k} {hit(k):.0%}" for k in levels)
          + f"  MRR {summary['mrr']:.2f}")
    missed = [r["id"] for r in ins if not r["rank"] or r["rank"] > args.k]
    if missed:
        print(f"  missed in top {args.k}: {', '.join(missed)}")

    # Closest-chunk distance for answerable vs out-of-scope questions, to pick an abstain threshold
    d_in = sorted(r["top_distance"] for r in ins if r["top_distance"] is not None)
    d_oos = sorted(r["top_distance"] for r in oos if r["top_distance"] is not None)
    if d_in and d_oos:
        print(f"  top distance: answerable {d_in[0]:.3f}–{d_in[-1]:.3f} (median {statistics.median(d_in):.3f}), "
              f"out of scope {d_oos[0]:.3f}–{d_oos[-1]:.3f}")
        summary["top_dist_in_max"], summary["top_dist_oos_min"] = d_in[-1], d_oos[0]
    s_in = sorted(r["top_score"] for r in ins if r.get("top_score") is not None)
    s_oos = sorted(r["top_score"] for r in oos if r.get("top_score") is not None)
    if s_in and s_oos:
        print(f"  top rerank score: answerable {s_in[0]:.2f}–{s_in[-1]:.2f} (median "
              f"{statistics.median(s_in):.2f}), out of scope {s_oos[0]:.2f}–{s_oos[-1]:.2f}")
        summary["top_score_in_min"], summary["top_score_oos_max"] = s_in[0], s_oos[-1]

    if not args.retrieve_only:
        # accuracy when the answer was retrieved, to separate retrieval errors from generation errors
        found = [r for r in ins if r["rank"] and r["rank"] <= args.k]
        summary.update({
            "answer_acc": sum(r["correct"] for r in ins) / len(ins),
            "answer_acc_when_retrieved": sum(r["correct"] for r in found) / len(found) if found else float("nan"),
            "refused_in_scope": sum(r["refused"] for r in ins),
            "oos_refusal_acc": sum(r["correct"] for r in oos) / len(oos) if oos else float("nan"),
            "cited_rate": sum(r["cited"] for r in ins) / len(ins),
            "abstained": sum(1 for r in rows if r.get("abstained")),
        })
        for key in ["embed_search_ms", "bm25_ms", "rerank_ms", "llm_ttft_ms", "llm_total_ms", "total_ms"]:
            vals = [r[key] for r in rows]
            summary[f"{key}_p50"] = statistics.median(vals)
            summary[f"{key}_p95"] = pct(vals, 95)
        summary["prompt_tokens_avg"] = statistics.mean(r["prompt_tokens"] or 0 for r in rows)
        summary["completion_tokens_avg"] = statistics.mean(r["completion_tokens"] or 0 for r in rows)

        print(f"Answers: accuracy {summary['answer_acc']:.0%} ({summary['answer_acc_when_retrieved']:.0%} when "
              f"the answer was retrieved), cited {summary['cited_rate']:.0%}, "
              f"refused answerable questions {summary['refused_in_scope']}, "
              f"refused out-of-scope {summary['oos_refusal_acc']:.0%}, "
              f"refused without calling the LLM {summary['abstained']}")
        wrong = [r["id"] for r in ins if not r["correct"]]
        if wrong:
            print(f"  wrong: {', '.join(wrong)}")
        print("Latency (P50 / P95, ms):")
        for key, name in [("embed_search_ms", "vector search"), ("bm25_ms", "BM25"), ("rerank_ms", "rerank"),
                          ("llm_ttft_ms", "LLM TTFT"), ("llm_total_ms", "LLM total"), ("total_ms", "end to end")]:
            print(f"  {name:14s} {summary[key + '_p50']:7.0f} / {summary[key + '_p95']:7.0f}")
        llm_share = summary["llm_total_ms_p50"] / summary["total_ms_p50"]
        print(f"  LLM share of end to end {llm_share:.0%}; avg prompt {summary['prompt_tokens_avg']:.0f} tokens, "
              f"avg output {summary['completion_tokens_avg']:.0f} tokens")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(f"{args.out}/{args.tag}-{stamp}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # Append to summary.csv; if the columns changed, rewrite it with the union of columns
    summary_path = f"{args.out}/summary.csv"
    old_rows = []
    if os.path.exists(summary_path):
        for r in csv.DictReader(open(summary_path), restkey="_extra"):
            r.pop("_extra", None)          # drop stray columns written by older versions
            old_rows.append(r)
    fields = list(old_rows[0].keys()) if old_rows else []
    fields += [k for k in summary if k not in fields]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old_rows)
        w.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()})
    print(f"\nPer-question details: {args.out}/{args.tag}-{stamp}.jsonl")


if __name__ == "__main__":
    main()
