"""
Tools the agent can call. Each tool reads the simulator's SQLite tables (what a NOC would see in
its metrics store, inventory and event log) or, for propose_fix, changes configuration after approval.

Times are given as "HH:MM" (UTC, on the incident day) or "now". Every result is a small JSON
object, so the model never has to read raw tables.
"""

import json
import math
import os
import re
import sys
from collections import Counter

from sim.simulator import DAY_START, FIX_ACTIONS

FIX_DESCRIPTIONS = {
    "dispatch_field_technician": "send a technician to restore a gateway's power or backhaul",
    "rotate_gateway_certificate": "issue and install a new TLS certificate on a gateway",
    "set_gateway_subbands": "set the US915 subbands a gateway listens on; params {\"subbands\": [n]}",
    "resync_gateway_clock": "re-lock a gateway's time source (GPS/PTP)",
    "update_device_appkey": "re-sync a device's AppKey from manufacturer records (device rejoins)",
    "reset_device_session": "accept a device's frame counter again after it restarted from 0",
    "set_device_rf_region": "set a device's RF region; params {\"rf_region\": \"US915\"}",
    "purge_downlink_queue": "drop all pending downlinks queued for a device",
    "set_service_profile_adr_margin": "set a service profile's ADR margin; params {\"adr_margin_db\": x}",
    "update_destination_role": "restore a destination's IAM role to one with the required permissions",
}

METRICS = {
    "uplinks": "accepted uplinks",
    "rejected_uplinks": "uplinks the network server rejected (e.g. frame counter)",
    "packet_loss": "share of uplinks lost, from gaps in frame counters (0..1)",
    "avg_snr": "average SNR of the best gateway, dB",
    "avg_rssi": "average RSSI of the best gateway, dBm",
    "gateways_per_uplink": "average number of gateways that received each uplink",
    "receptions": "uplink receptions per gateway",
    "clock_offset_ms": "average |gateway timestamp - network time| of receptions, ms",
    "class_b_unlocked": "uplinks from class B devices that report no beacon lock",
    "battery_pct": "average reported device battery, %",
    "pending_downlinks": "downlinks waiting in the queue at the end of the window",
}
GROUPS = ["site", "gateway", "device", "service_profile", "destination", "data_rate"]


def _ts(s, now):
    if s is None or s == "now":
        return now
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(s).strip())
    if not m:
        raise ValueError(f"time must be 'HH:MM' (UTC) or 'now', got {s!r}")
    return DAY_START + int(m[1]) * 3600 + int(m[2]) * 60


def _hhmm(t):
    return f"{(t - DAY_START) // 3600:02d}:{(t - DAY_START) % 3600 // 60:02d}"


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class NocTools:
    def __init__(self, sim, approver=None, use_docs=True, use_memory=True, docs=None):
        self.sim = sim
        self.approver = approver or (lambda proposal: (True, "auto-approved"))
        self.use_docs, self.use_memory = use_docs, use_memory
        self._docs = docs                    # a lorawan-rag RAG object, loaded on first use
        self.proposals = []                  # every propose_fix call and its outcome
        self.report = None                   # set by submit_report

    # ---------------------------------------------------------------- tool specs (OpenAI format)

    def specs(self):
        t = {"type": "string", "description": "'HH:MM' UTC on the incident day, or 'now'"}
        specs = [
            ("query_metrics",
             "Aggregate network metrics over a time window. Use group_by to find the worst sites, gateways, "
             "devices or profiles (sorted, top `limit`), or bucket_minutes for a time series. Metrics: "
             + "; ".join(f"{k} = {v}" for k, v in METRICS.items()),
             {"metric": {"type": "string", "enum": list(METRICS)},
              "start": t, "end": t,
              "group_by": {"type": "string", "enum": GROUPS},
              "bucket_minutes": {"type": "integer", "description": "time-series bucket size, e.g. 30"},
              "site": {"type": "string"}, "gateway_id": {"type": "string"}, "device_id": {"type": "string"},
              "service_profile": {"type": "string"}, "destination": {"type": "string"},
              "limit": {"type": "integer"}},
             ["metric", "start", "end"]),
            ("list_resources",
             "List resources with their key fields. Filters are optional and combine with AND.",
             {"resource_type": {"type": "string",
                                "enum": ["gateway", "device", "service_profile", "destination"]},
              "site": {"type": "string"},
              "filters": {"type": "object", "description": "field -> value, e.g. {\"join_status\": \"not_joined\", "
                                                           "\"device_class\": \"B\", \"connection_status\": \"disconnected\"}"},
              "limit": {"type": "integer"}},
             ["resource_type"]),
            ("get_resource",
             "Full configuration and recent activity of one gateway, device, service profile or destination.",
             {"resource_type": {"type": "string",
                                "enum": ["gateway", "device", "service_profile", "destination"]},
              "resource_id": {"type": "string"}},
             ["resource_type", "resource_id"]),
            ("list_events",
             "Event log (connections, joins, delivery errors, config changes with who made them). Returns counts "
             "by event type and resource, plus the most recent matching events.",
             {"start": t, "end": t, "resource_id": {"type": "string"}, "event_type": {"type": "string"},
              "resource_type": {"type": "string"}, "limit": {"type": "integer"}},
             ["start", "end"]),
            ("propose_fix",
             "Propose one configuration change. A human operator approves or rejects it; if approved it is "
             "applied immediately. Only propose a fix backed by evidence. Actions: "
             + "; ".join(f"{k} ({FIX_ACTIONS[k]}): {v}" for k, v in FIX_DESCRIPTIONS.items()),
             {"action": {"type": "string", "enum": list(FIX_ACTIONS)},
              "target": {"type": "string", "description": "resource id the action applies to"},
              "params": {"type": "object"},
              "evidence": {"type": "string", "description": "why this fixes the root cause, citing tool results"}},
             ["action", "target", "evidence"]),
            ("wait_and_observe",
             "Let the network run for some minutes (max 120) after a fix, then check metrics again to verify.",
             {"minutes": {"type": "integer"}}, ["minutes"]),
            ("submit_report",
             "Finish the incident. Call exactly once, at the end.",
             {"summary": {"type": "string"},
              "root_causes": {"type": "array", "items": {"type": "object", "properties": {
                  "target": {"type": "string"},
                  "fix_action": {"type": "string", "enum": list(FIX_ACTIONS)},
                  "explanation": {"type": "string"},
                  "verified": {"type": "boolean", "description": "symptoms gone after the fix"}},
                  "required": ["target", "fix_action", "explanation"]}},
              "ignored_signals": {"type": "array", "items": {"type": "string"},
                                  "description": "anomalies seen but judged unrelated or harmless"}},
             ["summary", "root_causes"]),
        ]
        if self.use_memory:
            specs.insert(4, ("search_past_incidents",
                             "Search the team's past incident reports (symptoms, root cause, resolution).",
                             {"query": {"type": "string"}, "k": {"type": "integer"}}, ["query"]))
        if self.use_docs:
            specs.insert(4, ("search_docs",
                             "Search the AWS IoT Core for LoRaWAN developer guide. Returns the most relevant passages.",
                             {"query": {"type": "string"}}, ["query"]))
        return [{"type": "function", "function": {
            "name": n, "description": d,
            "parameters": {"type": "object", "properties": p, "required": r}}} for n, d, p, r in specs]

    def call(self, name, args):
        """Run a tool; errors go back to the model as {"error": ...} so it can correct itself."""
        fn = getattr(self, "t_" + name, None)
        if fn is None or (name == "search_docs" and not self.use_docs) or \
                (name == "search_past_incidents" and not self.use_memory):
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (ValueError, TypeError, KeyError) as e:
            return {"error": str(e)}

    # ---------------------------------------------------------------- helpers

    def _q(self, sql, args=()):
        return self.sim.db.execute(sql, args).fetchall()

    def _window(self, start, end):
        now = self.sim.now
        t0, t1 = _ts(start, now), min(_ts(end, now), now)
        if t0 >= t1:
            raise ValueError("start must be before end (and before now)")
        return t0, t1

    # ---------------------------------------------------------------- read-only tools

    def t_query_metrics(self, metric, start, end, group_by=None, bucket_minutes=None, site=None,
                        gateway_id=None, device_id=None, service_profile=None, destination=None, limit=10):
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric}")
        t0, t1 = self._window(start, end)
        limit = max(1, min(int(limit or 10), 30))
        rx = metric in ("receptions", "clock_offset_ms")      # per reception rather than per uplink

        if metric == "pending_downlinks":
            where, args = ["dl.enqueued_ts<=?", "(dl.sent_ts IS NULL OR dl.sent_ts>?)", "dl.status!='purged'"], [t1, t1]
            for col, v in (("d.site", site), ("d.device_id", device_id), ("d.service_profile", service_profile)):
                if v:
                    where.append(f"{col}=?"); args.append(v)
            rows = self._q("SELECT d.device_id, COUNT(*) n FROM downlinks dl JOIN devices d USING (device_id) "
                           f"WHERE {' AND '.join(where)} GROUP BY d.device_id ORDER BY n DESC LIMIT ?", args + [limit])
            return {"metric": metric, "at": _hhmm(t1), "top_devices": [{"device": d, "pending": n} for d, n in rows]}

        frm = "uplinks u JOIN devices d USING (device_id)"
        if rx:
            frm += " JOIN receptions r ON r.uplink_id=u.id JOIN gateways g ON g.gateway_id=r.gateway_id"
        where, args = ["u.ts>=?", "u.ts<?"], [t0, t1]
        site_col = "g.site" if rx else "d.site"
        gw_col = "r.gateway_id" if rx else "u.best_gateway_id"
        for col, v in ((site_col, site), (gw_col, gateway_id), ("u.device_id", device_id),
                       ("d.service_profile", service_profile), ("d.destination", destination)):
            if v:
                where.append(f"{col}=?"); args.append(v)
        if metric != "rejected_uplinks":
            where.append("u.status='accepted'")
        if metric == "class_b_unlocked":
            where.append("d.device_class='B'")

        value = {"uplinks": "COUNT(*)", "rejected_uplinks": "COUNT(*)", "avg_snr": "AVG(u.best_snr)",
                 "avg_rssi": "AVG(u.best_rssi)", "gateways_per_uplink": "AVG(u.gateway_count)",
                 "receptions": "COUNT(*)", "clock_offset_ms": "AVG(ABS(r.gateway_time - u.ts)) * 1000",
                 "class_b_unlocked": "SUM(CASE WHEN u.beacon_locked=0 THEN 1 ELSE 0 END)",
                 "battery_pct": "AVG(u.battery_pct)"}.get(metric)
        if metric == "rejected_uplinks":
            where.append("u.status='rejected'")

        if group_by:
            if group_by not in GROUPS:
                raise ValueError(f"group_by must be one of {GROUPS}")
            if metric == "packet_loss" and group_by == "gateway":
                raise ValueError("lost packets were received by no gateway; group packet_loss by site/device/profile")
            key = {"site": site_col, "gateway": gw_col, "device": "u.device_id", "service_profile": "d.service_profile",
                   "destination": "d.destination", "data_rate": "u.data_rate"}[group_by]
        else:
            key = None
        bucket = int(bucket_minutes) * 60 if bucket_minutes else None
        if bucket and bucket < 300:
            raise ValueError("bucket_minutes must be at least 5")

        if metric == "packet_loss":
            # per device: expected = FCnt span, received = count; aggregate to the group / bucket
            gkey = key or "'all'"
            bkey = f"(u.ts-{t0})/{bucket}" if bucket else "0"
            rows = self._q(f"SELECT {gkey}, {bkey}, u.device_id, MIN(u.fcnt), MAX(u.fcnt), COUNT(*) FROM {frm} "
                           f"WHERE {' AND '.join(where)} GROUP BY 1, 2, 3", args)
            agg = {}
            for g, b, _, lo, hi, n in rows:
                e, r = agg.get((g, b), (0, 0))
                agg[(g, b)] = (e + hi - lo + 1, r + n)
            vals = {k: round(1 - r / e, 3) if e else 0.0 for k, (e, r) in agg.items()}
        else:
            gkey = key or "'all'"
            bkey = f"(u.ts-{t0})/{bucket}" if bucket else "0"
            rows = self._q(f"SELECT {gkey}, {bkey}, {value} FROM {frm} WHERE {' AND '.join(where)} GROUP BY 1, 2", args)
            vals = {(g, b): (round(v, 2) if isinstance(v, float) else (v or 0)) for g, b, v in rows}

        out = {"metric": metric, "window": f"{_hhmm(t0)}-{_hhmm(t1)}"}
        if bucket:
            # every bucket appears; buckets with no data are 0 for counts and null for averages
            n_b = -(-(t1 - t0) // bucket)
            empty = 0 if metric in ("uplinks", "rejected_uplinks", "receptions", "class_b_unlocked") else None
            series = {}
            for g in sorted({g for g, _ in vals} or (["all"] if not key else []), key=str):
                series[g] = [{"t": _hhmm(t0 + b * bucket), "value": vals.get((g, b), empty)} for b in range(n_b)]
            if key:
                keep = sorted(series, key=lambda g: -max(abs(p["value"] or 0) for p in series[g]))[:limit]
                out["series"] = {g: series[g] for g in keep}
            else:
                out["series"] = series.get("all", [])
        elif key:
            ranked = sorted(((g, v) for (g, _), v in vals.items()), key=lambda gv: -abs(gv[1]))
            if metric in ("uplinks", "receptions", "avg_snr", "avg_rssi", "gateways_per_uplink", "battery_pct"):
                ranked = sorted(ranked, key=lambda gv: gv[1])            # for these, low values are the anomaly
            out["groups"] = [{group_by: g, "value": v} for g, v in ranked[:limit]]
            out["groups_total"] = len(ranked)
            if metric == "receptions" and group_by == "gateway":
                heard = {g for g, _ in ranked}
                sql, a = "SELECT gateway_id FROM gateways", []
                if site:
                    sql += " WHERE site=?"; a = [site]
                silent = [g for (g,) in self._q(sql, a) if g not in heard]
                if silent:
                    out["gateways_with_zero_receptions"] = silent
        else:
            out["value"] = vals.get(("all", 0), 0)
        return out

    def t_list_resources(self, resource_type, site=None, filters=None, limit=50):
        cols = {"gateway": ("gateways", "gateway_id, site, connection_status, subbands, last_seen"),
                "device": ("devices", "device_id, site, device_class, activation, rf_region, service_profile, "
                                      "destination, join_status, data_rate, last_uplink, pending_downlinks"),
                "service_profile": ("service_profiles", "*"), "destination": ("destinations", "*")}
        if resource_type not in cols:
            raise ValueError("resource_type must be gateway, device, service_profile or destination")
        table, sel = cols[resource_type]
        where, args = [], []
        if site and resource_type in ("gateway", "device"):
            where.append("site=?"); args.append(site)
        allowed = {c[1] for c in self._q(f"PRAGMA table_info({table})")}
        for k, v in (filters or {}).items():
            if k not in allowed:
                raise ValueError(f"unknown field {k}; fields: {sorted(allowed)}")
            where.append(f"{k}=?"); args.append(v)
        sql = f"SELECT {sel} FROM {table}" + (f" WHERE {' AND '.join(where)}" if where else "")
        cur = self.sim.db.execute(sql, args)
        names = [c[0] for c in cur.description]
        rows = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in rows:
            for k in ("last_seen", "last_uplink"):
                if r.get(k):
                    r[k] = _hhmm(r[k])
        limit = max(1, min(int(limit or 50), 100))
        return {"count": len(rows), "resources": rows[:limit], "truncated": len(rows) > limit}

    def t_get_resource(self, resource_type, resource_id):
        now = self.sim.now
        if resource_type == "gateway":
            cur = self.sim.db.execute("SELECT * FROM gateways WHERE gateway_id=?", (resource_id,))
        elif resource_type == "device":
            cur = self.sim.db.execute("SELECT * FROM devices WHERE device_id=?", (resource_id,))
        elif resource_type == "service_profile":
            cur = self.sim.db.execute("SELECT * FROM service_profiles WHERE name=?", (resource_id,))
        elif resource_type == "destination":
            cur = self.sim.db.execute("SELECT * FROM destinations WHERE name=?", (resource_id,))
        else:
            raise ValueError("resource_type must be gateway, device, service_profile or destination")
        row = cur.fetchone()
        if row is None:
            return {"error": f"{resource_type} {resource_id} not found"}
        out = dict(zip([c[0] for c in cur.description], row))
        if resource_type == "gateway":
            out["last_seen"] = _hhmm(out["last_seen"]) if out["last_seen"] else None
            exp = out.pop("certificate_expiry")
            out["certificate_expires"] = "already expired" if exp <= now else f"in {(exp - now) // 86400} days"
            out["receptions_last_hour"] = self._q(
                "SELECT COUNT(*) FROM receptions r JOIN uplinks u ON u.id=r.uplink_id "
                "WHERE r.gateway_id=? AND u.ts>=?", (resource_id, now - 3600))[0][0]
        if resource_type == "device":
            for k in ("last_uplink", "created_at"):
                out[k] = _hhmm(out[k]) if out[k] else None
            ups = self._q("SELECT ts, fcnt, status, reject_reason, data_rate, gateway_count, best_snr, battery_pct "
                          "FROM uplinks WHERE device_id=? ORDER BY ts DESC LIMIT 6", (resource_id,))
            out["recent_uplinks"] = [{"t": _hhmm(t), "fcnt": f, "status": s, "reject_reason": rr, "dr": dr,
                                      "gateways": gc, "snr": sn, "battery": b}
                                     for t, f, s, rr, dr, gc, sn, b in ups]
            dl = self._q("SELECT MIN(enqueued_ts), COUNT(*) FROM downlinks WHERE device_id=? AND status='pending'",
                         (resource_id,))[0]
            if dl[1]:
                out["oldest_pending_downlink"] = _hhmm(dl[0])
        return out

    def t_list_events(self, start, end, resource_id=None, event_type=None, resource_type=None, limit=15):
        t0, t1 = self._window(start, end)
        where, args = ["ts>=?", "ts<?"], [t0, t1]
        for col, v in (("resource_id", resource_id), ("event_type", event_type)):
            if v:
                where.append(f"{col}=?"); args.append(v)
        if resource_type:
            # config changes are logged as resource_type "config"; a filter on "gateway" must still show
            # the config changes made to gateways
            where.append("(resource_type=? OR (event_type='config_updated' AND detail LIKE ?))")
            args += [resource_type, f'%"resource_type": "{resource_type}"%']
        rows = self._q(f"SELECT ts, resource_type, resource_id, event_type, detail FROM events "
                       f"WHERE {' AND '.join(where)} ORDER BY ts", args)
        counts = Counter((r[3], r[2]) for r in rows)
        limit = max(1, min(int(limit or 15), 40))
        # config changes are rare and important: always show them, then the most recent of the rest
        config = [r for r in rows if r[3] == "config_updated"]
        other = [r for r in rows if r[3] != "config_updated"]
        shown = sorted(config[-20:] + other[-limit:], key=lambda r: r[0])
        return {"window": f"{_hhmm(t0)}-{_hhmm(t1)}", "total": len(rows),
                "counts": [{"event_type": e, "resource_id": rid, "count": n} for (e, rid), n in counts.most_common(20)],
                "events": [{"t": _hhmm(t), "resource_type": rt, "resource_id": rid, "event_type": e,
                            "detail": d[:200]} for t, rt, rid, e, d in shown]}

    def t_search_past_incidents(self, query, k=3):
        rows = self._q("SELECT date, title, symptoms, root_cause, resolution FROM incidents")
        docs = [_tokens(" ".join(r)) for r in rows]
        n = len(docs)
        df = Counter(t for d in docs for t in set(d))
        q = set(_tokens(query))
        scored = []
        for r, d in zip(rows, docs):
            tf = Counter(d)
            s = sum(math.log(1 + n / df[t]) * tf[t] / (tf[t] + 1.2) for t in q if t in tf)
            scored.append((s, r))
        scored.sort(key=lambda x: -x[0])
        k = max(1, min(int(k or 3), 5))
        return {"incidents": [dict(zip(["date", "title", "symptoms", "root_cause", "resolution"], r))
                              for s, r in scored[:k] if s > 0]}

    def t_search_docs(self, query):
        if self._docs is None:
            try:
                self._docs = load_docs()
            except Exception as e:            # missing index or packages: tell the model, keep going
                self.use_docs = False
                return {"error": f"documentation search unavailable: {e}"}
        hits, _ = self._docs.retrieve(query, k=3)
        return {"passages": [{"section": h["section"], "page": h["page"], "text": h["text"][:900]} for h in hits]}

    # ---------------------------------------------------------------- actions

    def t_propose_fix(self, action, target, evidence, params=None):
        if action not in FIX_ACTIONS:
            raise ValueError(f"unknown action {action}")
        kind = FIX_ACTIONS[action]
        pool = {"gateway": self.sim.gateways, "device": self.sim.devices,
                "service_profile": self.sim.profiles, "destination": self.sim.destinations}[kind]
        if target not in pool:
            raise ValueError(f"{action} applies to a {kind}; {target} is not a known {kind}")
        proposal = {"t": _hhmm(self.sim.now), "action": action, "target": target, "params": params or {},
                    "evidence": evidence}
        approved, note = self.approver(proposal)
        proposal["approved"], proposal["note"] = approved, note
        if approved:
            proposal["result"] = self.sim.apply_fix(action, target, params or {})
            self.sim._write_state()
        self.proposals.append(proposal)
        return {"approved": approved, "note": note, "result": proposal.get("result"),
                "now": _hhmm(self.sim.now)}

    def t_wait_and_observe(self, minutes):
        minutes = max(5, min(int(minutes), 120))
        self.sim.run_until(self.sim.now + minutes * 60)
        return {"waited_minutes": minutes, "now": _hhmm(self.sim.now)}

    def t_submit_report(self, summary, root_causes, ignored_signals=None):
        self.report = {"summary": summary, "root_causes": root_causes, "ignored_signals": ignored_signals or []}
        return {"ok": True}


def load_docs():
    """The Project 2 retriever (hybrid search + rerank), without its LLM. Expects ../lorawan-rag."""
    root = os.environ.get("RAG_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "lorawan-rag"))
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"{root} not found (set RAG_DIR)")
    sys.path.insert(0, root)
    from rag import RAG
    return RAG(db=os.path.join(root, "chroma"), chunks=os.path.join(root, "data", "chunks.jsonl"), rerank=True,
               rerank_candidates=10)
