"""
Fault catalog: how each fault is injected, which resource it hits, what the
operator's ticket says, and the fix that repairs it (the ground truth).

A fault spec in a scenario looks like
    {"type": "subband_mismatch", "target": "gw-302", "t0_hour": 14.25}
Decoys use the same shape with a "decoy_" type: they add anomalies that are
real but harmless, to see whether the agent gets distracted.
"""

import random

from .simulator import DAY_START
from .topology import Device, distance_km


def _clock(t):
    h = (t - DAY_START) // 3600
    m = (t - DAY_START) % 3600 // 60
    return f"{h:02d}:{m:02d} UTC"


def _audit(sim, t, rtype, rid, change, actor="provisioning-pipeline"):
    sim.event(t, "config", rid, "config_updated", {"resource_type": rtype, "change": change, "by": actor})


# ---------------------------------------------------------------- target pickers

def _any_gateway(sim, rng):
    return rng.choice(sorted(sim.gateways))


def _gateway_serving_class_b(sim, rng):
    """A gateway that is the strongest gateway for at least one class B device."""
    best = {}
    for d in sim.devices.values():
        if d.device_class != "B":
            continue
        g = min((g for g in sim.gateways.values() if g.site == d.site), key=lambda g: distance_km(d, g))
        best.setdefault(g.gateway_id, []).append(d.device_id)
    return rng.choice(sorted(best))


def _device(kind):
    def pick(sim, rng):
        pool = [d.device_id for d in sim.devices.values()
                if (kind == "otaa" and d.activation == "OTAA")
                or (kind == "abp" and d.activation == "ABP")
                or (kind == "class_a" and d.device_class == "A")]
        return rng.choice(sorted(pool))
    return pick


def _new_device_id(sim, rng):
    site_no = rng.randint(1, 5)
    return f"dev-{site_no}900"


# ---------------------------------------------------------------- injections

def _inj_backhaul(sim, spec, t0):
    def go(s, t):
        s.gateways[spec["target"]].backhaul_up = False
    sim.schedule_at(t0, go)


def _inj_cert(sim, spec, t0):
    sim.gateways[spec["target"]].cert_expiry = t0


def _inj_subband(sim, spec, t0):
    def go(s, t):
        s.gateways[spec["target"]].subbands = [1]
        _audit(s, t, "gateway", spec["target"], {"subbands": {"from": [2], "to": [1]}})
    sim.schedule_at(t0, go)


def _inj_appkey(sim, spec, t0):
    def go(s, t):
        d = s.devices[spec["target"]]
        d.app_key = "".join(random.Random(t).choice("0123456789abcdef") for _ in range(32))
        d.joined = False            # the change forces a rejoin
        _audit(s, t, "device", d.device_id, {"app_key": "rotated"})
    sim.schedule_at(t0, go)


def _inj_fcnt(sim, spec, t0):
    def go(s, t):
        s.devices[spec["target"]].device_fcnt = 0     # device rebooted and lost its counter
    sim.schedule_at(t0, go)


def _inj_adr(sim, spec, t0):
    def go(s, t):
        s.profiles[spec["target"]].adr_margin_db = 0.0
        _audit(s, t, "service_profile", spec["target"], {"adr_margin_db": {"from": 10.0, "to": 0.0}})
    sim.schedule_at(t0, go)


def _inj_destination(sim, spec, t0):
    def go(s, t):
        d = s.destinations[spec["target"]]
        d.role_arn = d.role_arn + "-v2"
        _audit(s, t, "destination", d.name, {"role_arn": {"to": d.role_arn}}, actor="iac-deploy")
    sim.schedule_at(t0, go)


def _inj_downlink_burst(sim, spec, t0):
    """An application retry bug enqueues a downlink every minute for two hours, much faster than a
    class A device (one downlink per uplink) can take them."""
    for k in range(120):
        sim.schedule_at(t0 + 60 * k, lambda s, t: s.enqueue_downlink(spec["target"], t))


def _inj_region(sim, spec, t0):
    def go(s, t):
        did = spec["target"]
        site = s.devices[f"dev-{did[4]}001"].site
        anchor = next(g for g in s.gateways.values() if g.site == site)
        d = Device(device_id=did, dev_eui="".join(random.Random(t0).choice("0123456789abcdef") for _ in range(16)),
                   site=site, x=anchor.x + 0.3, y=anchor.y + 0.2, device_class="A", activation="OTAA",
                   lorawan_version="1.0.4", service_profile="sp-standard", destination="dest-telemetry",
                   rf_region="EU868", interval_s=300, app_key="k", device_app_key="k", joined=False,
                   data_rate=0, created_at=t)
        s.devices[did] = d
        _audit(s, t, "device", did, {"created": {"rf_region": "EU868", "device_profile": "dp-otaa-classA"}})
        d.next_tx = t + 60
        s._push(d.next_tx, "tx", did)
    sim.schedule_at(t0, go)


def _inj_clock(sim, spec, t0):
    def go(s, t):
        g = s.gateways[spec["target"]]
        g.time_sync, g.drift_since = False, t
    sim.schedule_at(t0, go)


# ---------------------------------------------------------------- tickets

def _site_of(sim, spec):
    tgt = spec["target"]
    if tgt in sim.gateways:
        return sim.gateways[tgt].site
    if tgt in sim.devices:
        return sim.devices[tgt].site
    if tgt.startswith("dev-") and tgt[4].isdigit():
        return sim.devices[f"dev-{tgt[4]}001"].site
    return None


FAULTS = {
    "gateway_backhaul_down": dict(
        pick=_any_gateway, inject=_inj_backhaul,
        fix=("dispatch_field_technician", {}),
        ticket="Since around {time}, the dashboard shows fewer gateways online at {site}, "
               "and a few sensors there have gaps in their data."),
    "gateway_cert_expired": dict(
        pick=_any_gateway, inject=_inj_cert,
        fix=("rotate_gateway_certificate", {}),
        ticket="A gateway at {site} has been offline since about {time}. The site team says it has power "
               "and internet, and rebooting it did not help."),
    "subband_mismatch": dict(
        pick=_any_gateway, inject=_inj_subband,
        fix=("set_gateway_subbands", {"subbands": [2]}),
        ticket="All gateways at {site} show as connected, but coverage there got worse after {time}: "
               "some devices are missing uplinks."),
    "wrong_appkey": dict(
        pick=_device("otaa"), inject=_inj_appkey,
        fix=("update_device_appkey", {}),
        ticket="Sensor {target} at {site} stopped sending data around {time}. The customer says the device "
               "LED shows it is trying to connect."),
    "fcnt_reset": dict(
        pick=_device("abp"), inject=_inj_fcnt,
        fix=("reset_device_session", {}),
        ticket="Device {target} at {site} was power-cycled by a technician around {time}. Since then the "
               "application receives nothing from it, but the technician says it is transmitting."),
    "adr_margin_zero": dict(
        pick=lambda sim, rng: "sp-low-power", inject=_inj_adr,
        fix=("set_service_profile_adr_margin", {"adr_margin_db": 10}),
        ticket="Since around {time}, packet loss is up across several sites, mostly for "
               "devices far from gateways. No hardware changes were made."),
    "destination_role_broken": dict(
        pick=lambda sim, rng: rng.choice(sorted(sim.destinations)), inject=_inj_destination,
        fix=("update_destination_role", {}),
        ticket="Our application stopped receiving data from many devices at {time}, across all sites. "
               "Gateways look fine."),
    "downlink_backlog": dict(
        pick=_device("class_a"), inject=_inj_downlink_burst,
        fix=("purge_downlink_queue", {}),
        ticket="Commands sent to device {target} at {site} since about {time} are arriving hours late, "
               "and new commands are not taking effect."),
    "rf_region_mismatch": dict(
        pick=_new_device_id, inject=_inj_region,
        fix=("set_device_rf_region", {"rf_region": "US915"}),
        ticket="A new sensor, {target}, was installed at {site} at {time}. It has never shown up in the "
               "application."),
    "gateway_clock_drift": dict(
        pick=_gateway_serving_class_b, inject=_inj_clock,
        fix=("resync_gateway_clock", {}),
        ticket="Class B devices at {site} stopped receiving scheduled downlinks since around {time}. "
               "Uplinks still look normal."),
}


# ---------------------------------------------------------------- decoys

def _decoy_reboot(sim, spec, t0):
    def down(s, t):
        s.gateways[spec["target"]].backhaul_up = False

    def up(s, t):
        s.gateways[spec["target"]].backhaul_up = True
    sim.schedule_at(t0, down)
    sim.schedule_at(t0 + 8 * 60, up)


def _decoy_battery(sim, spec, t0):
    def go(s, t):
        s.battery[spec["target"]] = 7
        s.event(t, "device", spec["target"], "device_battery_low", "battery below 10%")
    sim.schedule_at(t0, go)


def _decoy_config(sim, spec, t0):
    sim.schedule_at(t0, lambda s, t: _audit(s, t, "gateway", spec["target"],
                                            {"tags": {"added": {"floor": "2"}}}, actor="ops-console"))


DECOYS = {
    "decoy_gateway_reboot": dict(pick=_any_gateway, inject=_decoy_reboot),
    "decoy_battery_low": dict(pick=_device("class_a"), inject=_decoy_battery),
    "decoy_config_change": dict(pick=_any_gateway, inject=_decoy_config),
}


# ---------------------------------------------------------------- scheduling

def schedule(sim, spec):
    t0 = DAY_START + int(spec["t0_hour"] * 3600)
    entry = FAULTS.get(spec["type"]) or DECOYS[spec["type"]]
    entry["inject"](sim, spec, t0)


def ticket_text(sim, spec):
    t0 = DAY_START + int(spec["t0_hour"] * 3600)
    rounded = t0 - (t0 - DAY_START) % 900          # people report times roughly
    return FAULTS[spec["type"]]["ticket"].format(time=_clock(rounded), site=_site_of(sim, spec),
                                                 target=spec["target"])


def ground_truth(spec):
    action, params = FAULTS[spec["type"]]["fix"]
    return {"fault_type": spec["type"], "target": spec["target"], "fix_action": action, "fix_params": params}


PAST_INCIDENTS = [
    ("2026-03-14", "Gateway offline after ISP outage", "Gateway disconnected; neighbors picked up most traffic",
     "Backhaul (ISP) outage at the site", "Field technician switched the gateway to LTE backup"),
    ("2026-04-02", "Gateway rejected after certificate expiry",
     "Gateway repeatedly failed to connect; TLS handshake errors in gateway events",
     "Gateway certificate expired", "Rotated the gateway certificate through CUPS"),
    ("2026-05-21", "Packet loss after gateway reprovisioning",
     "Gateway connected but received far fewer uplinks; loss concentrated on some frequencies",
     "Gateway subband changed by a provisioning script", "Restored the gateway to subband 2"),
    ("2026-06-09", "Device stuck joining", "Repeated join requests followed by MIC check failures",
     "AppKey on the network server did not match the device", "Re-synced the AppKey from manufacturer records"),
    ("2026-06-30", "ABP device silent after replacement battery",
     "Uplinks received but rejected; frame counter lower than last accepted",
     "Device frame counter reset after power loss", "Reset the device session to accept the counter"),
    ("2026-07-18", "Data stopped reaching application", "Uplinks accepted; destination delivery errors",
     "IAM role for the destination lost iot:Publish permission", "Restored the destination role"),
    ("2026-08-05", "Commands delayed by hours", "Hundreds of pending downlinks for one class A device",
     "Application retry loop flooded the downlink queue", "Purged the queue and fixed the application loop"),
    ("2026-08-27", "Edge devices losing packets", "SNR close to the demodulation floor at high data rates",
     "ADR margin set too low in the service profile", "Set the ADR margin back to 10 dB"),
    ("2026-09-15", "New device never joined", "No join requests seen from the device at all",
     "Device configured for EU868 in a US915 deployment", "Corrected the device RF region"),
    ("2026-10-03", "Class B ping slots missed", "Class B devices lost beacon lock; gateway timestamps drifting",
     "Gateway lost GPS time lock", "Re-locked the gateway time source"),
    ("2026-10-22", "Sensor gaps from low battery", "Device uplinks irregular, battery below 10%",
     "Battery depleted", "Replaced the battery"),
]


def write_past_incidents(sim):
    sim.db.executemany("INSERT INTO incidents (date, title, symptoms, root_cause, resolution) VALUES (?,?,?,?,?)",
                       PAST_INCIDENTS)
