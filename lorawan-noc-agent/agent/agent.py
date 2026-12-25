"""
The agent loop: ticket -> tool calls (OpenAI function calling, Responses API) -> fixes with approval -> report.

    model -> tool_calls -> run each tool -> append results -> model -> ... -> submit_report

Limits: at most `max_tool_calls` tool calls per incident. When the budget runs out, the model is
told to submit its report and only submit_report is allowed.
"""

import json
import time

SYSTEM_PROMPT = """You are an on-call NOC engineer for a LoRaWAN network (US915, AWS IoT Core for LoRaWAN style).
You get a ticket and must find the root cause, fix it, and verify the fix with the tools.

Network: 5 sites (Warehouse North, Warehouse South, Cold Storage, Main Campus, Distribution Hub), 4 gateways
and 40 devices per site. Gateway ids look like gw-302 (site 3, gateway 2); device ids like dev-3017.
The current time is {now} UTC. Times in tools are 'HH:MM' UTC on the incident day.

How to work:
1. Triage: measure the symptom in the ticket and when it started (query_metrics with bucket_minutes or
   group_by, list_events). Compare with a quiet period earlier in the day.
2. Localize: find which resources are affected and which are not.
3. Root cause: inspect the suspects (get_resource, list_events for config changes and errors). Use
   search_docs and search_past_incidents when you are unsure what a signal means.
4. Fix: propose the smallest fix for each root cause, on the exact resource id (e.g. gw-302, not a site),
   with evidence. Never change a resource you have no evidence against. Propose a fix as soon as one root
   cause is clear; do not wait until every problem is investigated. A root cause you report but never fix
   counts as not fixed. Some anomalies are real but harmless (a short reboot, a low
   battery, a cosmetic config change): note them, do not fix them.
5. Verify: wait_and_observe (30-60 minutes), then check that the symptom is gone.
6. Call submit_report once, listing every root cause you fixed.

A ticket can describe more than one problem. You have a budget of {budget} tool calls: keep about 3 per
problem for propose_fix and verification, and avoid repeating a query you already ran.
Answer only through tools; be brief in any text."""


def _function_tools(specs):
    """Chat-style specs -> Responses API function tools."""
    return [{"type": "function", "name": f["function"]["name"], "description": f["function"]["description"],
             "parameters": f["function"]["parameters"], "strict": False} for f in specs]


def run_agent(ticket, tools, client, model, max_tool_calls=15, reasoning_effort=None, max_turns=30, log=None):
    """Runs on the OpenAI Responses API, which keeps the model's reasoning across tool turns
    (each request continues the previous one with previous_response_id).
    Returns a dict: report, proposals, tool_calls, turns, usage, elapsed_s, trace."""
    from .tools import _hhmm
    instructions = SYSTEM_PROMPT.format(now=_hhmm(tools.sim.now), budget=max_tool_calls)
    fn_tools = _function_tools(tools.specs())
    pending = [{"role": "user", "content": f"Ticket:\n{ticket}"}]
    prev_id = None
    n_calls, trace, forced = 0, [], False
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
    t_start = time.time()

    for turn in range(max_turns):
        kwargs = {"model": model, "instructions": instructions, "input": pending, "tools": fn_tools}
        if prev_id:
            kwargs["previous_response_id"] = prev_id
        if forced:
            kwargs["tool_choice"] = {"type": "function", "name": "submit_report"}
        if reasoning_effort and not model.startswith("gpt-4"):     # gpt-4o-mini is not a reasoning model
            kwargs["reasoning"] = {"effort": reasoning_effort}
        resp = client.responses.create(**kwargs)
        prev_id = resp.id
        u = resp.usage
        if u is not None:
            usage["prompt_tokens"] += u.input_tokens or 0
            usage["completion_tokens"] += u.output_tokens or 0
            d = getattr(u, "input_tokens_details", None)
            usage["cached_tokens"] += (getattr(d, "cached_tokens", 0) or 0) if d else 0
            d = getattr(u, "output_tokens_details", None)
            usage["reasoning_tokens"] += (getattr(d, "reasoning_tokens", 0) or 0) if d else 0

        calls = [it for it in resp.output if getattr(it, "type", None) == "function_call"]
        pending = []
        if not calls:
            if tools.report is not None:
                break
            # the model answered in text instead of calling a tool: nudge it toward the report
            pending = [{"role": "user", "content": "Use the tools. If you are done, call submit_report."}]
            forced = forced or n_calls >= max_tool_calls
            continue

        for c in calls:
            try:
                args = json.loads(c.arguments or "{}")
            except json.JSONDecodeError:
                args, result = {}, {"error": "arguments were not valid JSON"}
            else:
                if n_calls >= max_tool_calls and c.name != "submit_report":
                    result = {"error": "tool budget exhausted; call submit_report now"}
                else:
                    result = tools.call(c.name, args)
                    n_calls += 1
            trace.append({"turn": turn, "tool": c.name, "args": args, "result": result})
            if log:
                log(c.name, args, result)
            # tell the model how much budget is left with every result, not just once in the prompt
            out = dict(result) if isinstance(result, dict) else {"result": result}
            out["tool_calls_left"] = max(0, max_tool_calls - n_calls)
            pending.append({"type": "function_call_output", "call_id": c.call_id,
                            "output": json.dumps(out, default=str)})
        if tools.report is not None:
            break
        if n_calls >= max_tool_calls:
            forced = True
            pending.append({"role": "user", "content": "Tool budget used up. Call submit_report now."})

    return {"report": tools.report, "proposals": tools.proposals, "tool_calls": n_calls, "turns": turn + 1,
            "usage": usage, "elapsed_s": round(time.time() - t_start, 1), "trace": trace}
