"""
Checks that every fault type is (1) absent from a healthy network, (2) visible
in the data after it is injected, and (3) gone after the correct fix.

    python -m tests.check_faults
"""

import json

from sim import faults
from sim.scenarios import generate
from sim.simulator import DAY_START, Simulator


def q(sim, sql, *args):
    return sim.db.execute(sql, args).fetchone()[0]


def loss_rate(sim, profile, t_from, t_to):
    """Share of uplinks lost (from FCnt gaps) for devices in a service profile."""
    rows = sim.db.execute(
        "SELECT u.device_id, MIN(fcnt), MAX(fcnt), COUNT(*) FROM uplinks u JOIN devices d USING (device_id) "
        "WHERE d.service_profile=? AND u.ts BETWEEN ? AND ? GROUP BY u.device_id", (profile, t_from, t_to)).fetchall()
    expected = sum(hi - lo + 1 for _, lo, hi, _ in rows)
    got = sum(n for *_, n in rows)
    return 1 - got / expected if expected else 0.0


def symptom(sim, ftype, target, t_from, t_to):
    """A number that is clearly non-zero while the fault is active."""
    if ftype in ("gateway_backhaul_down", "subband_mismatch"):
        n = q(sim, "SELECT COUNT(*) FROM receptions r JOIN uplinks u ON u.id=r.uplink_id "
                   "WHERE r.gateway_id=? AND u.ts BETWEEN ? AND ?", target, t_from, t_to)
        return 1 if n == 0 else 0
    if ftype == "gateway_cert_expired":
        return q(sim, "SELECT COUNT(*) FROM events WHERE resource_id=? AND event_type='gateway_connection_rejected' "
                      "AND ts BETWEEN ? AND ?", target, t_from, t_to)
    if ftype == "wrong_appkey":
        return q(sim, "SELECT COUNT(*) FROM events WHERE resource_id=? AND event_type='join_failed' "
                      "AND ts BETWEEN ? AND ?", target, t_from, t_to)
    if ftype == "fcnt_reset":
        return q(sim, "SELECT COUNT(*) FROM uplinks WHERE device_id=? AND status='rejected' AND ts BETWEEN ? AND ?",
                 target, t_from, t_to)
    if ftype == "adr_margin_zero":
        return round(loss_rate(sim, target, t_from, t_to), 3)
    if ftype == "destination_role_broken":
        return q(sim, "SELECT COUNT(*) FROM events WHERE resource_id=? AND event_type='destination_delivery_failed' "
                      "AND ts BETWEEN ? AND ?", target, t_from, t_to)
    if ftype == "downlink_backlog":
        # downlinks waiting at the end of the window
        return q(sim, "SELECT COUNT(*) FROM downlinks WHERE device_id=? AND enqueued_ts<=? "
                      "AND (sent_ts IS NULL OR sent_ts>?) AND status!='purged'", target, t_to, t_to)
    if ftype == "rf_region_mismatch":
        joined = q(sim, "SELECT COUNT(*) FROM events WHERE resource_id=? AND event_type='join_accept'", target)
        return 0 if joined else 1
    if ftype == "gateway_clock_drift":
        return q(sim, "SELECT COUNT(*) FROM uplinks u JOIN devices d USING (device_id) WHERE d.device_class='B' "
                      "AND u.beacon_locked=0 AND u.best_gateway_id=? AND u.ts BETWEEN ? AND ?", target, t_from, t_to)
    raise ValueError(ftype)


def main():
    scenarios = [s for s in generate() if s["difficulty"] == "single"]
    seen, ok_all = set(), True
    print(f"{'fault':26s} {'target':14s} {'before':>8s} {'during':>8s} {'after fix':>9s}  result")
    for sc in scenarios:
        f = sc["faults"][0]
        if f["type"] in seen:
            continue
        seen.add(f["type"])
        sim = Simulator(sc)
        t0 = DAY_START + int(f["t0_hour"] * 3600)
        sim.run_until(sim.now)
        before = symptom(sim, f["type"], f["target"], DAY_START + 3600, t0 - 60)
        during = symptom(sim, f["type"], f["target"], t0 + 1800, sim.now)
        gt = sc["ground_truth"][0]
        sim.apply_fix(gt["fix_action"], gt["target"], gt["fix_params"])
        t_fix = sim.now
        sim.run_until(t_fix + 2 * 3600)
        after = symptom(sim, f["type"], f["target"], t_fix + 900, sim.now)
        if f["type"] == "adr_margin_zero":
            ok = during > 2 * max(before, 0.01) and after < during / 2
        elif f["type"] == "rf_region_mismatch":
            ok = during == 1 and after == 0              # "before" does not apply: the device is new
        else:
            ok = before == 0 and during > 0 and after == 0
        ok_all &= ok
        print(f"{f['type']:26s} {f['target']:14s} {before!s:>8s} {during!s:>8s} {after!s:>9s}  {'OK' if ok else 'FAIL'}")

    # a healthy network should show none of the error signals
    sim = Simulator({"seed": 4242, "faults": [], "decoys": []})
    sim.run_until(sim.now)
    noise = {k: q(sim, f"SELECT COUNT(*) FROM events WHERE event_type='{k}'") for k in
             ["gateway_disconnected", "gateway_connection_rejected", "join_failed", "destination_delivery_failed",
              "class_b_beacon_lost"]}
    noise["rejected_uplinks"] = q(sim, "SELECT COUNT(*) FROM uplinks WHERE status='rejected'")
    print("\nhealthy network error signals:", json.dumps(noise))
    print("baseline loss (all devices): "
          f"{(loss_rate(sim, 'sp-standard', DAY_START, sim.now) + loss_rate(sim, 'sp-low-power', DAY_START, sim.now)) / 2:.3f}")
    print("\nALL OK" if ok_all and not any(noise.values()) else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
