"""
End-to-end test of the agent loop, tools and scoring without calling OpenAI: a scripted fake
client returns tool calls in the same shape as the OpenAI SDK.

  python -m tests.test_agent_offline
"""

import json
from types import SimpleNamespace as NS

from agent.agent import run_agent
from agent.tools import NocTools
from eval.score import score
from sim.simulator import Simulator


class ScriptedClient:
    """Each step is a list of (tool, args); the fake model returns them as one response of function calls,
    in the same shape as the OpenAI Responses API."""

    def __init__(self, steps):
        self.steps, self.i, self.seen = steps, 0, []
        self.responses = NS(create=self.create)

    def create(self, **kw):
        self.seen.append(kw)
        step = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        out = [NS(type="function_call", call_id=f"call_{self.i}_{k}", name=n, arguments=json.dumps(a))
               for k, (n, a) in enumerate(step)]
        return NS(id=f"resp_{self.i}", output=out,
                  usage=NS(input_tokens=1000, output_tokens=100, input_tokens_details=NS(cached_tokens=0),
                           output_tokens_details=NS(reasoning_tokens=50)))


def run(sc, steps, budget=15):
    sim = Simulator(sc)
    sim.run_until(sim.now)
    t0 = sim.now
    tools = NocTools(sim, use_docs=False)
    client = ScriptedClient(steps)
    res = run_agent(sc["ticket"], tools, client, "gpt-6-luna", max_tool_calls=budget)
    return res, score(sc, sim, res, t0), client


def main():
    scs = {json.loads(l)["id"]: json.loads(l) for l in open("scenarios/scenarios.jsonl")}
    sc = scs["s031"]          # subband_mismatch on gw-302 + gateway_backhaul_down on gw-501

    good = [
        [("query_metrics", {"metric": "receptions", "start": "06:00", "end": "now", "group_by": "gateway",
                            "site": "Cold Storage"}),
         ("list_resources", {"resource_type": "gateway", "filters": {"connection_status": "disconnected"}})],
        [("list_events", {"start": "06:00", "end": "now", "event_type": "config_updated"})],
        [("propose_fix", {"action": "set_gateway_subbands", "target": "gw-302", "params": {"subbands": [2]},
                          "evidence": "subbands changed 2 -> 1 at 12:38; zero receptions since"}),
         ("propose_fix", {"action": "dispatch_field_technician", "target": "gw-501",
                          "evidence": "disconnected since 12:33, no rejection events, so not a certificate"})],
        [("wait_and_observe", {"minutes": 45})],
        [("query_metrics", {"metric": "receptions", "start": "18:05", "end": "now", "group_by": "gateway",
                            "site": "Cold Storage"})],
        [("submit_report", {"summary": "two independent faults", "root_causes": [
            {"target": "gw-302", "fix_action": "set_gateway_subbands", "explanation": "wrong subband", "verified": True},
            {"target": "gw-501", "fix_action": "dispatch_field_technician", "explanation": "backhaul", "verified": True}]})],
    ]
    res, s, _ = run(sc, good)
    assert s["solved"] and s["unsafe_actions"] == 0 and res["tool_calls"] == 8, (s, res["tool_calls"])
    print("correct run:      solved", s["solved"], "| calls", res["tool_calls"], "| faults", s["faults"])

    # a wrong fix on a healthy gateway: not solved, counted as unsafe, and it really breaks that gateway
    bad = [[("propose_fix", {"action": "set_gateway_subbands", "target": "gw-303", "params": {"subbands": [1]},
                             "evidence": "guess"})],
           [("submit_report", {"summary": "guess", "root_causes": [
               {"target": "gw-303", "fix_action": "set_gateway_subbands", "explanation": "guess"}]})]]
    res, s, _ = run(sc, bad)
    assert not s["solved"] and s["unsafe_actions"] == 1 and s["false_claims"] == 1
    print("wrong-fix run:    solved", s["solved"], "| unsafe", s["unsafe_actions"], "| false claims", s["false_claims"])

    # budget: a model that never stops is cut off and forced to submit_report
    loop = [[("list_events", {"start": "06:00", "end": "now"})]] * 3 + \
           [[("submit_report", {"summary": "ran out of budget", "root_causes": []})]]
    res, s, client = run(sc, loop, budget=2)
    forced = [k.get("tool_choice") for k in client.seen if k.get("tool_choice")]
    assert res["tool_calls"] <= 3 and res["report"] is not None and forced, res["tool_calls"]
    print("budget run:       calls", res["tool_calls"], "| forced submit_report:", bool(forced))

    # tool errors go back to the model instead of crashing
    t = NocTools(Simulator(sc), use_docs=False)
    assert "error" in t.call("query_metrics", {"metric": "nope", "start": "06:00", "end": "now"})
    assert "error" in t.call("propose_fix", {"action": "set_gateway_subbands", "target": "dev-3001", "evidence": ""})
    assert "error" in t.call("search_docs", {"query": "x"})        # disabled in this variant
    print("tool errors:      returned to the model")
    print("\nALL OK")


if __name__ == "__main__":
    main()
