"""
Offline test of the LangChain agent (agent/agent_lc.py): a scripted chat model stands in for OpenAI and
returns tool calls in LangChain's format. Covers both modes, the budget rules, the text-only nudge,
human approval through HumanInTheLoopMiddleware, call order, and the same agent with its tools reached
over MCP (mcp_server.py started over stdio). No API calls.

  python -m tests.test_agent_lc_offline
"""

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.agent_lc import run_agent_lc, run_agent_lc_mcp
from agent.tools import NocTools
from eval.score import score
from sim.simulator import Simulator


class ScriptedChatModel(BaseChatModel):
    """Each step is a list of (tool, args), or a string for a text-only answer. When the agent forces a
    tool (tool_choice), the model obeys, like a real one."""
    steps: list
    i: int = 0
    tool_choice: str | None = None
    seen: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, tool_choice=None, **kw):
        return self.model_copy(update={"tool_choice": tool_choice}) if tool_choice else self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        root = self.__dict__.get("_root", self)
        root.seen.append({"messages": messages, "tool_choice": self.tool_choice})
        usage = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
                 "output_token_details": {"reasoning": 50}}
        if self.tool_choice == "submit_report":
            calls = [("submit_report", {"summary": "budget used", "root_causes": []})]
        else:
            step = root.steps[min(root.i, len(root.steps) - 1)]
            root.i += 1
            if isinstance(step, str):
                return ChatResult(generations=[ChatGeneration(message=AIMessage(step, usage_metadata=usage))])
            calls = step
        msg = AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"call_{len(root.seen)}_{k}"}
                                        for k, (n, a) in enumerate(calls)], usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def run(sc, steps, mode="full", budget=15, approver=None):
    sim = Simulator(sc)
    sim.run_until(sim.now)
    t0 = sim.now
    noc = NocTools(sim, use_docs=False)
    model = ScriptedChatModel(steps=steps, seen=[])
    model.__dict__["_root"] = model
    res = run_agent_lc(sc["ticket"], noc, "scripted", max_tool_calls=budget, mode=mode,
                       approver=approver, chat_model=model)
    return res, score(sc, sim, res, t0), model


def main():
    scs = {json.loads(l)["id"]: json.loads(l) for l in open("scenarios/scenarios.jsonl")}
    sc = scs["s031"]          # subband_mismatch on gw-302 + gateway_backhaul_down on gw-501
    fix_302 = ("propose_fix", {"action": "set_gateway_subbands", "target": "gw-302", "params": {"subbands": [2]},
                               "evidence": "subbands changed 2 -> 1 at 12:38"})
    fix_501 = ("propose_fix", {"action": "dispatch_field_technician", "target": "gw-501",
                               "evidence": "disconnected since 12:33"})
    report = ("submit_report", {"summary": "two faults fixed", "root_causes": [
        {"target": "gw-302", "fix_action": "set_gateway_subbands", "explanation": "wrong subband", "verified": True},
        {"target": "gw-501", "fix_action": "dispatch_field_technician", "explanation": "backhaul", "verified": True}]})
    good = [[("query_metrics", {"metric": "receptions", "start": "06:00", "end": "now", "group_by": "gateway",
                                "site": "Cold Storage"})],
            [("list_events", {"start": "06:00", "end": "now", "event_type": "config_updated"})],
            [fix_302, fix_501], [("wait_and_observe", {"minutes": 45})], [report]]

    # 1. full mode solves s031; every tool result carries tool_calls_left; the run ends at submit_report
    res, s, model = run(sc, good)
    print("1. full mode:", s["solved"], "| tool calls", res["tool_calls"], "| model calls", len(model.seen))
    assert s["solved"] and res["tool_calls"] == 6 and len(model.seen) == 5      # no extra call after the report
    tool_msgs = [m for m in model.seen[-1]["messages"] if isinstance(m, ToolMessage)]
    assert json.loads(tool_msgs[-1].content)["tool_calls_left"] == 10
    assert res["usage"]["prompt_tokens"] == 5000 and res["usage"]["reasoning_tokens"] == 250

    # 2. budget: calls over the budget are refused and submit_report is forced
    query = [("query_metrics", {"metric": "uplinks", "start": "06:00", "end": "now"})] * 2
    res, s, model = run(sc, [query] * 10, budget=5)
    refused = [t for t in res["trace"] if "exhausted" in str(t["result"])]
    print("2. budget 5:", res["tool_calls"], "calls run,", len(refused), "refused, forced:",
          model.seen[-1]["tool_choice"], "| report:", res["report"] is not None)
    assert res["tool_calls"] == 6 and refused and model.seen[-1]["tool_choice"] == "submit_report"
    assert res["report"] is not None                    # 5 queries + the forced submit_report

    # 3. a text-only answer is nudged back to the tools
    res, s, model = run(sc, ["I think gw-302 is the problem."] + good)
    print("3. text answer nudged:", s["solved"])
    assert s["solved"]

    # 4. basic mode: nothing enforced, no tool_calls_left
    res, s, model = run(sc, good, mode="basic")
    tool_msgs = [m for m in model.seen[-1]["messages"] if isinstance(m, ToolMessage)]
    print("4. basic mode:", s["solved"], "| tool_calls_left in results:", "tool_calls_left" in tool_msgs[-1].content)
    assert s["solved"] and "tool_calls_left" not in tool_msgs[-1].content

    # 5. human approval via HumanInTheLoopMiddleware: gw-501 rejected, gw-302 approved
    asked = []

    def approver(p):
        asked.append(p["target"])
        return (p["target"] == "gw-302", "approved" if p["target"] == "gw-302" else "rejected: need more evidence")
    res, s, model = run(sc, good, approver=approver)
    applied = [p["target"] for p in res["proposals"]]
    print("5. approval: asked", asked, "| applied", applied, "| solved", s["solved"])
    assert asked == ["gw-302", "gw-501"] and applied == ["gw-302"] and not s["solved"]

    # 6. several calls in one turn run one at a time, in the model's order (LangGraph starts them in parallel)
    one_turn = [[fix_302, ("wait_and_observe", {"minutes": 30}), fix_501, ("wait_and_observe", {"minutes": 30})],
                [report]]
    for _ in range(5):
        res, s, model = run(sc, one_turn)
        order = [t["tool"] for t in res["trace"]]
        times = [p["t"] for p in res["proposals"]]
        assert order[:4] == ["propose_fix", "wait_and_observe", "propose_fix", "wait_and_observe"], order
        assert times == ["18:00", "18:30"], times
    print("6. one turn, 4 calls, 5 runs: always in order; fixes at", times)

    # 7. the same agent with its tools over MCP: same ticket, scored by the server
    def mcp(steps, **kw):
        model = ScriptedChatModel(steps=steps, seen=[])
        model.__dict__["_root"] = model
        return run_agent_lc_mcp("s031", "scripted", chat_model=model, server_args=("--score", "--no-docs"), **kw)
    res = mcp(good)
    print("7. over MCP:", res["score"]["solved"], "| tool calls", res["tool_calls"], "| ticket ok",
          res["ticket"] == sc["ticket"])
    assert res["score"]["solved"] and res["tool_calls"] == 6 and res["ticket"] == sc["ticket"]
    res = mcp(one_turn)
    assert [t["tool"] for t in res["trace"]][:4] == ["propose_fix", "wait_and_observe", "propose_fix",
                                                     "wait_and_observe"]
    res = mcp([query] * 10, max_tool_calls=5)              # budget over MCP; forced report
    assert res["tool_calls"] == 6 and res["report"] is not None and not res["score"]["solved"]
    res = mcp(["no tools from me"] * 10, mode="basic")       # no report at all: the harness gets the score
    assert res["report"] is None and res["score"]["submitted"] is False
    print("   order, budget and no-report scoring also hold over MCP")
    print("\nALL OK")


if __name__ == "__main__":
    main()
