"""
Run the agent on the scenarios and score each run.

  python -m eval.run_eval --model gpt-6-luna                     # all 50 scenarios, full agent
  python -m eval.run_eval --model gpt-6.1-terra --variant no-docs
  python -m eval.run_eval --model gpt-6-luna --ids s001,s031     # a few scenarios
  python -m eval.run_eval --framework langchain --lc-mode full   # the LangChain agent (agent/agent_lc.py)
  python -m eval.run_eval --framework langchain --tools mcp      # ... with its tools over MCP (mcp_server.py)
  python -m eval.summarize                                        # table of all runs

Variants: full | no-docs | no-memory | bare (neither docs nor past incidents).
Results go to runs/<model>__<variant>.jsonl, one line per scenario; scenarios already in the file
are skipped, so an interrupted run can be resumed.
"""

import argparse
import json
import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from agent.agent import run_agent
from agent.llm import make_client
from agent.tools import NocTools
from eval.score import cost_usd, score
from sim.simulator import Simulator

VARIANTS = {"full": (True, True), "no-docs": (False, True), "no-memory": (True, False), "bare": (False, False)}


def run_one(sc, client, args, docs):
    use_docs, use_memory = VARIANTS[args.variant]
    if args.framework == "langchain" and args.tools == "mcp":
        return run_one_mcp(sc, args, use_docs, use_memory)
    sim = Simulator(sc)
    sim.run_until(sim.now)
    t_start = sim.now
    tools = NocTools(sim, use_docs=use_docs, use_memory=use_memory, docs=docs)   # eval: every fix auto-approved
    if args.framework == "langchain":
        from agent.agent_lc import run_agent_lc
        res = run_agent_lc(sc["ticket"], tools, args.model, max_tool_calls=args.budget,
                           reasoning_effort=args.reasoning_effort, mode=args.lc_mode)
    else:
        res = run_agent(sc["ticket"], tools, client, args.model, max_tool_calls=args.budget,
                        reasoning_effort=args.reasoning_effort)
    s = score(sc, sim, res, t_start)
    return {"id": sc["id"], "difficulty": sc["difficulty"], "model": args.model, "variant": args.variant,
            "framework": args.framework if args.framework == "native" else f"langchain-{args.lc_mode}",
            "budget": args.budget, "reasoning_effort": args.reasoning_effort,
            **s, "tool_calls": res["tool_calls"], "turns": res["turns"], "usage": res["usage"],
            "cost_usd": cost_usd(args.model, res["usage"]), "elapsed_s": res["elapsed_s"],
            "report": res["report"], "proposals": res["proposals"],
            "trace": [{"tool": t["tool"], "args": t["args"]} for t in res["trace"]]}


def run_one_mcp(sc, args, use_docs, use_memory):
    """The LangChain agent with its tools over MCP: each scenario starts its own mcp_server.py, which also
    scores the run (--score), with the same score() as above."""
    from agent.agent_lc import run_agent_lc_mcp
    server_args = ("--score",) + (() if use_docs else ("--no-docs",)) + (() if use_memory else ("--no-memory",))
    res = run_agent_lc_mcp(sc["id"], args.model, max_tool_calls=args.budget, reasoning_effort=args.reasoning_effort,
                           mode=args.lc_mode, server_args=server_args)
    return {"id": sc["id"], "difficulty": sc["difficulty"], "model": args.model, "variant": args.variant,
            "framework": f"langchain-{args.lc_mode}-mcp", "budget": args.budget,
            "reasoning_effort": args.reasoning_effort,
            **res["score"], "tool_calls": res["tool_calls"], "turns": res["turns"], "usage": res["usage"],
            "cost_usd": cost_usd(args.model, res["usage"]), "elapsed_s": res["elapsed_s"],
            "report": res["report"], "proposals": res["proposals"],
            "trace": [{"tool": t["tool"], "args": t["args"]} for t in res["trace"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--ids", help="comma-separated scenario ids")
    ap.add_argument("--difficulty", choices=["single", "multi", "decoy"])
    ap.add_argument("--budget", type=int, default=15)
    ap.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--framework", default="native", choices=["native", "langchain"],
                    help="native = agent/agent.py; langchain = agent/agent_lc.py")
    ap.add_argument("--lc-mode", default="full", choices=["basic", "full"],
                    help="LangChain only: basic = built-in middleware; full = plus the budget rules of agent.py")
    ap.add_argument("--tools", default="inprocess", choices=["inprocess", "mcp"],
                    help="LangChain only: call NocTools directly, or over MCP through mcp_server.py")
    args = ap.parse_args()

    scs = [json.loads(l) for l in open("scenarios/scenarios.jsonl")]
    if args.ids:
        keep = set(args.ids.split(","))
        scs = [s for s in scs if s["id"] in keep]
    if args.difficulty:
        scs = [s for s in scs if s["difficulty"] == args.difficulty]

    os.makedirs("runs", exist_ok=True)
    name = f"{args.model}__{args.variant}"
    if args.framework == "langchain":
        name += f"__langchain-{args.lc_mode}" + ("-mcp" if args.tools == "mcp" else "")
    name += f"__{args.tag}" if args.tag else ""
    path = f"runs/{name}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["id"] for l in open(path)}
    todo = [s for s in scs if s["id"] not in done]
    print(f"{name}: {len(todo)} to run ({len(done)} already in {path})")

    client = make_client()
    docs = None
    if VARIANTS[args.variant][0] and not (args.framework == "langchain" and args.tools == "mcp"):
        from agent.tools import load_docs
        try:
            docs = load_docs()           # one retriever shared by all workers
        except Exception as e:
            print(f"warning: documentation search unavailable ({e}); search_docs will return an error")

    lock = threading.Lock()
    with ThreadPoolExecutor(args.workers) as pool, open(path, "a") as out:
        futs = {pool.submit(run_one, s, client, args, docs): s["id"] for s in todo}
        for f in as_completed(futs):
            sid = futs[f]
            try:
                r = f.result()
            except Exception:
                print(f"{sid}: ERROR\n{traceback.format_exc()}")
                continue
            with lock:
                out.write(json.dumps(r, default=str) + "\n")
                out.flush()
            print(f"{sid} {r['difficulty']:6s} solved={r['solved']!s:5s} diagnosed={r['diagnosed_all']!s:5s} "
                  f"fixed={r['fixed_all']!s:5s} unsafe={r['unsafe_actions']} calls={r['tool_calls']:2d} "
                  f"tokens={r['usage']['prompt_tokens'] + r['usage']['completion_tokens']:6d} "
                  f"${r['cost_usd'] or 0:.4f} {r['elapsed_s']:5.1f}s")


if __name__ == "__main__":
    main()
