"""Summarize all runs in runs/*.jsonl as a markdown table (overall and by difficulty)."""

import glob
import json
import statistics as st


def row(rs):
    n = len(rs)
    pct = lambda k: f"{100 * sum(bool(r[k]) for r in rs) / n:.0f}%"
    cost = [r["cost_usd"] for r in rs if r["cost_usd"] is not None]
    return [str(n), pct("solved"), pct("diagnosed_all"), pct("fixed_all"),
            str(sum(r["unsafe_actions"] for r in rs)), str(sum(r["decoy_hits"] for r in rs)),
            f"{st.mean(r['tool_calls'] for r in rs):.1f}",
            f"{st.mean(r['usage']['prompt_tokens'] + r['usage']['completion_tokens'] for r in rs) / 1000:.1f}k",
            f"${sum(cost) / len(cost):.4f}" if cost else "-",
            f"{st.median(r['elapsed_s'] for r in rs):.0f}s"]


def main():
    head = ["run", "subset", "n", "solved", "diagnosed", "fixed", "unsafe", "decoy hits", "calls/incident",
            "tokens/incident", "cost/incident", "median time"]
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for path in sorted(glob.glob("runs/*.jsonl")):
        rs = [json.loads(l) for l in open(path)]
        if not rs:
            continue
        name = path[5:-6]
        print("| " + " | ".join([name, "all"] + row(rs)) + " |")
        for d in ("single", "multi", "decoy"):
            sub = [r for r in rs if r["difficulty"] == d]
            if sub:
                print("| " + " | ".join(["", d] + row(sub)) + " |")


if __name__ == "__main__":
    main()
