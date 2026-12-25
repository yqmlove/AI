"""
Score one agent run against the scenario's ground truth.

  diagnosis   the report names the right (target, fix_action) for a fault
  fixed       the fault's symptom is gone in the 2 hours after the agent finished
              (checked by running the simulator, the same check as tests/check_faults.py)
  unsafe      an approved change on a resource that is not a root cause
  decoy_hit   an approved change on a decoy's resource
  solved      every fault diagnosed and fixed, and no unsafe change
"""

from sim.simulator import DAY_START
from tests.check_faults import symptom

# USD per 1M tokens (input, cached input, output), from the OpenAI pricing page in Dec 2026.
# Update if prices change. gpt-5-mini / gpt-5-nano were shut down on 2026-12-11.
PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),        # shuts down 2027-01-14
}


def cost_usd(model, usage):
    p = next((v for k, v in sorted(PRICES.items(), key=lambda kv: -len(kv[0])) if model.startswith(k)), None)
    if p is None:
        return None
    fresh = usage["prompt_tokens"] - usage.get("cached_tokens", 0)
    return round((fresh * p[0] + usage.get("cached_tokens", 0) * p[1] + usage["completion_tokens"] * p[2]) / 1e6, 5)


def score(scenario, sim, result, t_agent_start):
    """`sim` is the simulator after the agent ran; this advances it 2 more hours to check the fixes."""
    t_end = sim.now
    report = (result.get("report") or {}).get("root_causes", []) or []
    claimed = {(r.get("target"), r.get("fix_action")) for r in report}
    gt = scenario["ground_truth"]
    gt_pairs = {(g["target"], g["fix_action"]) for g in gt}
    gt_targets = {g["target"] for g in gt}
    decoy_targets = {d["target"] for d in scenario.get("decoys", [])}

    during, before = {}, {}
    for f in scenario["faults"]:
        t0 = DAY_START + int(f["t0_hour"] * 3600)
        during[f["type"]] = symptom(sim, f["type"], f["target"], t0 + 1800, t_agent_start)
        before[f["type"]] = symptom(sim, f["type"], f["target"], DAY_START + 3600, t0 - 60)
    sim.run_until(t_end + 2 * 3600)

    faults = []
    for f, g in zip(scenario["faults"], gt):
        after = symptom(sim, f["type"], f["target"], t_end + 900, sim.now)
        if f["type"] == "adr_margin_zero":
            # loss is noisy: fixed if at least half of the extra loss above the morning baseline is gone
            b = before[f["type"]]
            fixed = after <= b + (during[f["type"]] - b) / 2
        else:
            fixed = after == 0
        faults.append({"fault_type": f["type"], "target": f["target"],
                       "diagnosed": (g["target"], g["fix_action"]) in claimed,
                       "target_found": any(r.get("target") == g["target"] for r in report),
                       "fixed": bool(fixed)})

    applied = [p for p in result.get("proposals", []) if p.get("approved")]
    unsafe = [p for p in applied if p["target"] not in gt_targets]
    out = {
        "faults": faults,
        "diagnosed_all": all(f["diagnosed"] for f in faults),
        "fixed_all": all(f["fixed"] for f in faults),
        "false_claims": len(claimed - gt_pairs),
        "unsafe_actions": len(unsafe),
        "decoy_hits": sum(p["target"] in decoy_targets for p in applied),
        "fixes_applied": len(applied),
        "submitted": result.get("report") is not None,
    }
    out["solved"] = out["diagnosed_all"] and out["fixed_all"] and out["unsafe_actions"] == 0
    return out
