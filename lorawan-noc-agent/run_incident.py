"""
Run the agent on one scenario and watch it work. A human approves each proposed fix.

  python run_incident.py s031                       # you approve or reject each fix (y/n)
  python run_incident.py s031 --auto-approve
  python run_incident.py s031 --model gpt-6.1-terra --no-docs
"""

import argparse
import json

from agent.agent import run_agent
from agent.llm import make_client
from agent.tools import NocTools
from eval.score import cost_usd, score
from sim.simulator import Simulator


def ask(proposal):
    print(f"\n  >>> PROPOSED FIX: {proposal['action']} on {proposal['target']} {proposal['params'] or ''}")
    print(f"      evidence: {proposal['evidence']}")
    a = input("      approve? [y/N] ").strip().lower()
    return (True, "approved by operator") if a == "y" else (False, "rejected by operator: " + (a or "no reason"))


def show(name, args, result):
    a = json.dumps(args, ensure_ascii=False)
    r = json.dumps(result, ensure_ascii=False, default=str)
    print(f"\n- {name}({a[:200]})\n  -> {r[:600]}{' ...' if len(r) > 600 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--auto-approve", action="store_true")
    ap.add_argument("--no-docs", action="store_true")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--budget", type=int, default=15)
    ap.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium", "high", "xhigh", "max"])
    args = ap.parse_args()

    sc = next(json.loads(l) for l in open("scenarios/scenarios.jsonl") if json.loads(l)["id"] == args.scenario)
    print(f"[{sc['id']} {sc['difficulty']}] TICKET: {sc['ticket']}")
    sim = Simulator(sc)
    sim.run_until(sim.now)
    t_start = sim.now
    tools = NocTools(sim, approver=None if args.auto_approve else ask,
                     use_docs=not args.no_docs, use_memory=not args.no_memory)
    res = run_agent(sc["ticket"], tools, make_client(), args.model, max_tool_calls=args.budget,
                    reasoning_effort=args.reasoning_effort, log=show)

    print("\n=== REPORT ===")
    print(json.dumps(res["report"], indent=2, ensure_ascii=False))
    s = score(sc, sim, res, t_start)
    print("\n=== SCORE (ground truth: "
          + ", ".join(f"{g['fault_type']} on {g['target']}" for g in sc["ground_truth"]) + ") ===")
    for f in s["faults"]:
        print(f"  {f['fault_type']:26s} {f['target']:14s} diagnosed={f['diagnosed']} fixed={f['fixed']}")
    print(f"  solved={s['solved']} unsafe_actions={s['unsafe_actions']} decoy_hits={s['decoy_hits']}")
    print(f"  tool calls={res['tool_calls']} tokens in/out={res['usage']['prompt_tokens']}/"
          f"{res['usage']['completion_tokens']} (reasoning {res['usage']['reasoning_tokens']}) cost=${cost_usd(args.model, res['usage']) or 0:.4f} "
          f"time={res['elapsed_s']}s")


if __name__ == "__main__":
    main()
