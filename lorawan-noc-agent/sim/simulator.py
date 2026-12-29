"""
Event-driven simulator of a LoRaWAN network served by AWS IoT Core for LoRaWAN.

It produces what an operator would see -- uplinks, per-gateway receptions,
events, configuration and gateway status -- in a SQLite database. Faults are
changes to configuration or state at a given time; fixes are configuration
changes too, so whether a fix worked is decided by running the network forward,
not by comparing strings.

Usage
    sim = Simulator(scenario)            # scenario dict from scenarios.py
    sim.run_until(sim.now)               # simulate up to "now" and write the DB
    sim.apply_fix("set_gateway_subbands", "gw-302", {"subbands": [2]})
    sim.run_until(sim.now + 2 * 3600)    # watch the network after the fix
"""

import heapq
import json
import random
import sqlite3
from datetime import datetime, timezone

from . import radio
from .topology import build_network, distance_km

DAY_START = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())
KEEPALIVE_S = 60
REJECT_RETRY_S = 300
DRIFT_S_PER_HOUR = 0.5          # clock drift once a gateway loses GPS/PTP lock
BEACON_TOLERANCE_S = 0.02       # class B devices lose the beacon beyond this offset

SCHEMA = """
CREATE TABLE gateways (gateway_id TEXT PRIMARY KEY, eui TEXT, site TEXT, rf_region TEXT, subbands TEXT,
    connection_status TEXT, last_seen INTEGER, certificate_expiry INTEGER, time_source TEXT);
CREATE TABLE devices (device_id TEXT PRIMARY KEY, dev_eui TEXT, site TEXT, device_class TEXT, activation TEXT,
    lorawan_version TEXT, rf_region TEXT, subband INTEGER, service_profile TEXT, destination TEXT,
    uplink_interval_s INTEGER, join_status TEXT, data_rate INTEGER, last_uplink INTEGER,
    server_last_fcnt INTEGER, pending_downlinks INTEGER, created_at INTEGER);
CREATE TABLE service_profiles (name TEXT PRIMARY KEY, adr_margin_db REAL, add_gw_metadata INTEGER);
CREATE TABLE destinations (name TEXT PRIMARY KEY, rule_name TEXT, role_arn TEXT);
CREATE TABLE uplinks (id INTEGER PRIMARY KEY, ts INTEGER, device_id TEXT, fcnt INTEGER, data_rate INTEGER,
    frequency_mhz REAL, gateway_count INTEGER, best_gateway_id TEXT, best_rssi REAL, best_snr REAL,
    status TEXT, reject_reason TEXT, battery_pct INTEGER, beacon_locked INTEGER);
CREATE TABLE receptions (uplink_id INTEGER, gateway_id TEXT, rssi REAL, snr REAL, gateway_time REAL);
CREATE TABLE events (id INTEGER PRIMARY KEY, ts INTEGER, resource_type TEXT, resource_id TEXT,
    event_type TEXT, detail TEXT);
CREATE TABLE downlinks (id INTEGER PRIMARY KEY, device_id TEXT, enqueued_ts INTEGER, sent_ts INTEGER,
    status TEXT);
CREATE TABLE incidents (id INTEGER PRIMARY KEY, date TEXT, title TEXT, symptoms TEXT, root_cause TEXT,
    resolution TEXT);
CREATE INDEX idx_uplinks_dev_ts ON uplinks (device_id, ts);
CREATE INDEX idx_uplinks_ts ON uplinks (ts);
CREATE INDEX idx_rx_gw ON receptions (gateway_id);
CREATE INDEX idx_rx_up ON receptions (uplink_id);
CREATE INDEX idx_events_ts ON events (ts);
"""

# Configuration changes the operator (or the agent) can make. Each one maps to
# the fault it repairs in faults.py, but the simulator applies them blindly:
# a "fix" on the wrong resource changes that resource and can break it.
FIX_ACTIONS = {
    "dispatch_field_technician": "gateway",       # on-site repair of power/backhaul
    "rotate_gateway_certificate": "gateway",
    "set_gateway_subbands": "gateway",            # params: {"subbands": [2]}
    "resync_gateway_clock": "gateway",
    "update_device_appkey": "device",             # re-sync AppKey from manufacturer records
    "reset_device_session": "device",             # accept the device's frame counter again
    "set_device_rf_region": "device",             # params: {"rf_region": "US915"}
    "purge_downlink_queue": "device",
    "set_service_profile_adr_margin": "service_profile",   # params: {"adr_margin_db": 10}
    "update_destination_role": "destination",     # restore a role with the right permissions
}


class Simulator:
    def __init__(self, scenario, db_path=":memory:"):
        from . import faults   # local import to avoid a cycle
        self.scenario = scenario
        self.rng = random.Random(scenario["seed"] * 7919 + 1)
        gws, devs, profiles, dests = build_network(scenario["seed"])
        self.gateways = {g.gateway_id: g for g in gws}
        self.devices = {d.device_id: d for d in devs}
        self.profiles = profiles
        self.destinations = dests
        self.good_role = {name: d.role_arn for name, d in dests.items()}
        self.battery = {d.device_id: self.rng.randint(40, 100) for d in devs}

        self.t = DAY_START
        self.now = DAY_START + scenario.get("now_hour", 18) * 3600
        self.queue = []              # (time, seq, kind, payload)
        self._seq = 0
        self.dl_pending = {}         # device_id -> [downlink ids]
        self.applied_fixes = []

        # check_same_thread=False: LangChain's agent runs tools in worker threads (NocMiddleware in
        # agent/agent_lc.py runs them one at a time, so the connection is never used by two threads at once)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self._init_links()
        self._init_schedule()
        for f in scenario.get("faults", []) + scenario.get("decoys", []):
            faults.schedule(self, f)
        faults.write_past_incidents(self)

    # ------------------------------------------------------------ setup

    def _push(self, t, kind, payload=None):
        self._seq += 1
        heapq.heappush(self.queue, (t, self._seq, kind, payload))

    def _init_links(self):
        """Settle each device's data rate with ADR before the day starts."""
        for dev in self.devices.values():
            snrs = []
            for _ in range(10):
                best = max(radio.link(distance_km(dev, g), self.rng)[1]
                           for g in self.gateways.values() if g.site == dev.site)
                snrs.append(best)
            dev.snr_history = snrs
            dev.data_rate = radio.adr_data_rate(max(snrs), self.profiles[dev.service_profile].adr_margin_db)

    def _init_schedule(self):
        for g in self.gateways.values():
            g.last_seen = self.t
            self._push(self.t + self.rng.randint(0, KEEPALIVE_S), "keepalive", g.gateway_id)
        for d in self.devices.values():
            d.next_tx = self.t + self.rng.randint(0, d.interval_s)
            self._push(d.next_tx, "tx", d.device_id)

    # ------------------------------------------------------------ helpers

    def event(self, ts, rtype, rid, etype, detail=""):
        if not isinstance(detail, str):
            detail = json.dumps(detail)
        self.db.execute("INSERT INTO events (ts, resource_type, resource_id, event_type, detail) VALUES (?,?,?,?,?)",
                        (ts, rtype, rid, etype, detail))

    def gateway_online(self, g, t):
        return g.backhaul_up and g.cert_expiry > t

    def clock_offset(self, g, t):
        if g.time_sync or g.drift_since is None:
            return 0.0
        return (t - g.drift_since) / 3600 * DRIFT_S_PER_HOUR

    def schedule_at(self, t, fn):
        """Run fn(sim, t) at time t (used by faults and decoys)."""
        self._push(t, "call", fn)

    # ------------------------------------------------------------ main loop

    def run_until(self, t_end):
        while self.queue and self.queue[0][0] <= t_end:
            t, _, kind, payload = heapq.heappop(self.queue)
            self.t = t
            if kind == "keepalive":
                self._keepalive(self.gateways[payload])
            elif kind == "tx":
                self._transmit(self.devices[payload])
            elif kind == "call":
                payload(self, t)
        self.t = t_end
        self.now = max(self.now, t_end)
        self._write_state()
        self.db.commit()

    def _keepalive(self, g):
        t = self.t
        if self.gateway_online(g, t):
            if not g.connected:
                g.connected = True
                self.event(t, "gateway", g.gateway_id, "gateway_connected", "LNS websocket connected")
            g.last_seen = t
        else:
            if g.connected:
                g.connected = False
                self.event(t, "gateway", g.gateway_id, "gateway_disconnected", "keepalive timeout")
            if g.backhaul_up and g.cert_expiry <= t and (t - g.last_seen) % REJECT_RETRY_S < KEEPALIVE_S:
                self.event(t, "gateway", g.gateway_id, "gateway_connection_rejected",
                           "TLS handshake failed: server rejected client certificate (certificate expired)")
        self._push(t + KEEPALIVE_S, "keepalive", g.gateway_id)

    def _receptions(self, dev, dr, channel_mhz, channel_subband):
        """Which gateways hear this transmission, and how well."""
        out = []
        for g in self.gateways.values():
            if g.site != dev.site or not g.connected:
                continue
            if dev.rf_region != g.rf_region or channel_subband not in g.subbands:
                continue
            rssi, snr = radio.link(distance_km(dev, g), self.rng)
            if radio.demodulates(snr, dr):
                out.append((g, rssi, snr))
        return out

    def _transmit(self, dev):
        t = self.t
        if dev.rf_region == "US915":
            ch = self.rng.choice(radio.subband_channels(dev.subband))
            freq, sb = radio.us915_uplink_channel_mhz(ch), radio.channel_subband(ch)
        else:                                   # e.g. an EU868 device in a US915 network
            freq, sb = self.rng.choice([868.1, 868.3, 868.5]), None

        if not dev.joined:
            self._join_attempt(dev, freq, sb)
        else:
            self._uplink(dev, freq, sb)
        dev.next_tx = t + dev.interval_s + self.rng.randint(-20, 20)
        self._push(dev.next_tx, "tx", dev.device_id)

    def _join_attempt(self, dev, freq, sb):
        t = self.t
        rx = self._receptions(dev, 0, freq, sb)        # join requests go out at DR0
        if not rx:
            return
        g = max(rx, key=lambda r: r[2])[0]
        self.event(t, "device", dev.device_id, "join_request", {"gateway": g.gateway_id, "frequency_mhz": freq})
        if dev.app_key != dev.device_app_key:
            self.event(t, "device", dev.device_id, "join_failed",
                       "MIC check failed for JoinRequest (AppKey mismatch)")
            return
        dev.joined = True
        dev.device_fcnt, dev.server_last_fcnt = 0, -1
        self.event(t, "device", dev.device_id, "join_accept", {"gateway": g.gateway_id})

    def _uplink(self, dev, freq, sb):
        t = self.t
        fcnt = dev.device_fcnt
        dev.device_fcnt += 1
        rx = self._receptions(dev, dev.data_rate, freq, sb)
        if not rx:
            return                               # lost: the operator only sees a gap in FCnt
        best = max(rx, key=lambda r: r[2])
        if fcnt > dev.server_last_fcnt:
            status, reason = "accepted", None
            dev.server_last_fcnt = fcnt
        else:
            status, reason = "rejected", f"FCnt {fcnt} not greater than last accepted {dev.server_last_fcnt}"

        # class B: the device stays synchronised only if its strongest gateway's clock is right
        beacon = None
        if dev.device_class == "B":
            ok = abs(self.clock_offset(best[0], t)) <= BEACON_TOLERANCE_S
            if dev.beacon_locked and not ok:
                self.event(t, "device", dev.device_id, "class_b_beacon_lost",
                           "device reported loss of beacon lock; ping slots disabled")
            if ok and not dev.beacon_locked:
                self.event(t, "device", dev.device_id, "class_b_beacon_acquired", "beacon lock acquired")
            dev.beacon_locked = ok
            beacon = int(ok)

        self.battery[dev.device_id] = max(1, self.battery.setdefault(dev.device_id, 100)
                                          - (1 if self.rng.random() < 0.002 else 0))
        cur = self.db.execute(
            "INSERT INTO uplinks (ts, device_id, fcnt, data_rate, frequency_mhz, gateway_count, best_gateway_id, "
            "best_rssi, best_snr, status, reject_reason, battery_pct, beacon_locked) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (t, dev.device_id, fcnt, dev.data_rate, freq, len(rx), best[0].gateway_id, best[1], best[2],
             status, reason, self.battery[dev.device_id], beacon))
        uid = cur.lastrowid
        self.db.executemany("INSERT INTO receptions VALUES (?,?,?,?,?)",
                            [(uid, g.gateway_id, rssi, snr, round(t + self.clock_offset(g, t), 3))
                             for g, rssi, snr in rx])
        if status != "accepted":
            return

        # ADR on the network server
        dev.snr_history = (dev.snr_history + [best[2]])[-20:]
        margin = self.profiles[dev.service_profile].adr_margin_db
        new_dr = radio.adr_data_rate(max(dev.snr_history), margin)
        if new_dr != dev.data_rate:
            dev.data_rate = new_dr

        # deliver to the destination
        dest = self.destinations[dev.destination]
        if dest.role_arn != self.good_role[dest.name]:
            self.event(t, "destination", dest.name, "destination_delivery_failed",
                       {"device": dev.device_id, "error": f"AccessDeniedException: {dest.role_arn} is not "
                                                         f"authorized to perform iot:Publish"})

        # class A: one pending downlink goes out in the receive window after an uplink
        pending = self.dl_pending.get(dev.device_id)
        if pending:
            dl = pending.pop(0)
            self.db.execute("UPDATE downlinks SET sent_ts=?, status='sent' WHERE id=?", (t + 1, dl))

    # ------------------------------------------------------------ downlinks (used by faults)

    def enqueue_downlink(self, device_id, t):
        cur = self.db.execute("INSERT INTO downlinks (device_id, enqueued_ts, status) VALUES (?,?, 'pending')",
                              (device_id, t))
        self.dl_pending.setdefault(device_id, []).append(cur.lastrowid)

    # ------------------------------------------------------------ fixes

    def apply_fix(self, action, target, params=None):
        """Apply a configuration change now. Returns a short description of what changed."""
        params = params or {}
        t = self.now
        kind = FIX_ACTIONS.get(action)
        if kind is None:
            raise ValueError(f"unknown action {action}")
        table = {"gateway": self.gateways, "device": self.devices,
                 "service_profile": self.profiles, "destination": self.destinations}[kind]
        if target not in table:
            raise ValueError(f"unknown {kind} {target}")
        obj = table[target]
        self.applied_fixes.append({"ts": t, "action": action, "target": target, "params": params})

        if action == "dispatch_field_technician":
            obj.backhaul_up = True
            msg = "field technician restored power and backhaul on site"
        elif action == "rotate_gateway_certificate":
            obj.cert_expiry = t + 365 * 86400
            msg = "new gateway certificate issued and installed"
        elif action == "set_gateway_subbands":
            obj.subbands = list(params.get("subbands", [2]))
            msg = f"gateway subbands set to {obj.subbands}"
        elif action == "resync_gateway_clock":
            obj.time_sync, obj.drift_since = True, None
            msg = "gateway time source re-locked"
        elif action == "update_device_appkey":
            obj.app_key = obj.device_app_key
            msg = "AppKey re-synced from manufacturer records; device will rejoin"
        elif action == "reset_device_session":
            obj.server_last_fcnt = -1
            msg = "frame counter reset accepted for device"
        elif action == "set_device_rf_region":
            obj.rf_region = params.get("rf_region", "US915")
            msg = f"device RF region set to {obj.rf_region}"
        elif action == "purge_downlink_queue":
            ids = self.dl_pending.pop(target, [])
            self.db.executemany("UPDATE downlinks SET status='purged' WHERE id=?", [(i,) for i in ids])
            msg = f"purged {len(ids)} pending downlinks"
        elif action == "set_service_profile_adr_margin":
            obj.adr_margin_db = float(params.get("adr_margin_db", 10))
            msg = f"ADR margin set to {obj.adr_margin_db} dB"
        elif action == "update_destination_role":
            obj.role_arn = self.good_role[target]
            msg = f"destination role set to {obj.role_arn}"
        self.event(t, "config", target, "config_updated", {"action": action, "params": params, "by": "operator"})
        self.db.commit()
        return msg

    # ------------------------------------------------------------ snapshot tables

    def _write_state(self):
        db = self.db
        db.execute("DELETE FROM gateways")
        db.executemany("INSERT INTO gateways VALUES (?,?,?,?,?,?,?,?,?)", [
            (g.gateway_id, g.eui, g.site, g.rf_region, json.dumps(g.subbands),
             "connected" if g.connected else "disconnected", g.last_seen, g.cert_expiry, "GPS")
            for g in self.gateways.values()])
        db.execute("DELETE FROM devices")
        db.executemany("INSERT INTO devices VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
            (d.device_id, d.dev_eui, d.site, d.device_class, d.activation, d.lorawan_version, d.rf_region,
             d.subband, d.service_profile, d.destination, d.interval_s,
             "joined" if d.joined else "not_joined", d.data_rate, None, d.server_last_fcnt,
             len(self.dl_pending.get(d.device_id, [])), d.created_at or None)
            for d in self.devices.values()])
        db.execute("UPDATE devices SET last_uplink = (SELECT MAX(ts) FROM uplinks u "
                   "WHERE u.device_id = devices.device_id AND u.status='accepted')")
        db.execute("DELETE FROM service_profiles")
        db.executemany("INSERT INTO service_profiles VALUES (?,?,?)",
                       [(p.name, p.adr_margin_db, int(p.add_gw_metadata)) for p in self.profiles.values()])
        db.execute("DELETE FROM destinations")
        db.executemany("INSERT INTO destinations VALUES (?,?,?)",
                       [(d.name, d.rule_name, d.role_arn) for d in self.destinations.values()])
