"""
The agent loop: ticket -> tool calls (OpenAI function calling, Responses API) -> fixes with approval -> report.

    model -> tool_calls -> run each tool -> append results -> model -> ... -> submit_report

Limits: at most `max_tool_calls` tool calls per incident. When the budget runs out, the model is
told to submit its report and only submit_report is allowed.
"""

import json
import os
import time

# The system prompt lives in system_prompt.md next to this file, so it can be read and edited on its own.
# Placeholders: {now} (current simulated time, HH:MM UTC) and {budget} (tool-call budget).
PROMPT_PATH = os.path.join(os.path.dirname(__file__), "system_prompt.md")


def load_system_prompt(now, budget, path=PROMPT_PATH):
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    return text.replace("{now}", now).replace("{budget}", str(budget))


def _function_tools(specs):
    """Chat-style specs -> Responses API function tools."""
    return [{"type": "function", "name": f["function"]["name"], "description": f["function"]["description"],
             "parameters": f["function"]["parameters"], "strict": False} for f in specs]


def run_agent(ticket, tools, client, model, max_tool_calls=15, reasoning_effort=None, max_turns=30, log=None):
    """Runs on the OpenAI Responses API, which keeps the model's reasoning across tool turns
    (each request continues the previous one with previous_response_id).
    Returns a dict: report, proposals, tool_calls, turns, usage, elapsed_s, trace."""
    from .tools import _hhmm
    instructions = load_system_prompt(_hhmm(tools.sim.now), max_tool_calls)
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
