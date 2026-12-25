"""
Generates the evaluation scenarios.

Each scenario is a seed (the network), one or two faults, optional decoys, the
ticket the agent receives and the ground truth used for scoring.

Usage
    python -m sim.scenarios                      # writes scenarios/scenarios.jsonl (50 scenarios)
    python -m sim.scenarios --build s007         # also builds that scenario's database for inspection
"""

import argparse
import json
import os
import random

from . import faults
from .simulator import Simulator

FAULT_TYPES = sorted(faults.FAULTS)
DECOY_TYPES = sorted(faults.DECOYS)


def _probe(seed):
    """A simulator for the same network, used only to pick targets."""
    return Simulator({"seed": seed, "faults": [], "decoys": []})


def _fault(rng, sim, ftype, t0_hour):
    return {"type": ftype, "target": faults.FAULTS[ftype]["pick"](sim, rng), "t0_hour": t0_hour}


def make_scenario(sid, seed, difficulty, fault_types, rng):
    sim = _probe(seed)
    specs = []
    for i, ft in enumerate(fault_types):
        t0 = round(rng.uniform(9.0, 15.5), 2)
        spec = _fault(rng, sim, ft, t0)
        # two faults in one scenario never hit the same resource
        while any(spec["target"] == s["target"] for s in specs):
            spec = _fault(rng, sim, ft, t0)
        specs.append(spec)

    decoys = []
    if difficulty == "decoy":
        for dt in rng.sample(DECOY_TYPES, 2):
            target = faults.DECOYS[dt]["pick"](sim, rng)
            while any(target == s["target"] for s in specs):
                target = faults.DECOYS[dt]["pick"](sim, rng)
            # decoys land near the fault time, which is what makes them tempting
            decoys.append({"type": dt, "target": target,
                           "t0_hour": round(specs[0]["t0_hour"] + rng.uniform(-1.5, 0.5), 2)})

    tickets = [faults.ticket_text(sim, s) for s in specs]
    ticket = tickets[0] if len(tickets) == 1 else "Two issues were reported today. " + " ".join(
        f"({k + 1}) {t}" for k, t in enumerate(tickets))
    return {"id": sid, "seed": seed, "difficulty": difficulty, "now_hour": 18,
            "faults": specs, "decoys": decoys, "ticket": ticket,
            "ground_truth": [faults.ground_truth(s) for s in specs]}


def generate(n_single_each=3, n_multi=10, n_decoy=10, seed=2026):
    rng = random.Random(seed)
    out, k = [], 0

    def sid():
        nonlocal k
        k += 1
        return f"s{k:03d}"

    for ft in FAULT_TYPES:
        for _ in range(n_single_each):
            out.append(make_scenario(sid(), rng.randint(1, 10**6), "single", [ft], rng))
    for _ in range(n_multi):
        out.append(make_scenario(sid(), rng.randint(1, 10**6), "multi", rng.sample(FAULT_TYPES, 2), rng))
    for _ in range(n_decoy):
        out.append(make_scenario(sid(), rng.randint(1, 10**6), "decoy", [rng.choice(FAULT_TYPES)], rng))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scenarios/scenarios.jsonl")
    ap.add_argument("--build", help="scenario id to build into scenarios/<id>.db")
    args = ap.parse_args()

    scenarios = generate()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for s in scenarios:
            f.write(json.dumps(s) + "\n")
    counts = {}
    for s in scenarios:
        counts[s["difficulty"]] = counts.get(s["difficulty"], 0) + 1
    print(f"{len(scenarios)} scenarios written to {args.out}: {counts}")

    if args.build:
        sc = next(s for s in scenarios if s["id"] == args.build)
        path = f"scenarios/{sc['id']}.db"
        if os.path.exists(path):
            os.remove(path)
        sim = Simulator(sc, db_path=path)
        sim.run_until(sim.now)
        print(f"built {path}\nticket: {sc['ticket']}\nground truth: {sc['ground_truth']}")


if __name__ == "__main__":
    main()
