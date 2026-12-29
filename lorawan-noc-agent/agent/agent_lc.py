"""
The same NOC agent built with LangChain 1.x, to compare a framework with the hand-written loop in agent.py.
The system prompt, the scenarios and the scoring are shared with agent.py.

    loop        create_agent (LangGraph runtime): model -> tool calls -> tools -> model ... until no tool calls
    tools       in-process: NocTools.specs() -> StructuredTools, called directly (run_agent_lc)
                over MCP:   langchain.mcp.MCPAdapter starts mcp_server.py over stdio and adapts its tools
                            (run_agent_lc_mcp); the server config is the same JSON as in the README
    mode basic  built-in middleware only: ModelCallLimitMiddleware (at most 30 model calls). The budget is
                stated in the prompt but nothing enforces it
    mode full   + NocMiddleware, the rules agent.py has: tool_calls_left in every tool result, calls over
                budget refused, submit_report forced once the budget is used, text-only turns nudged
    approval    approver given -> HumanInTheLoopMiddleware pauses before every propose_fix (LangGraph
                interrupt), and the approver's answer resumes the run

Both functions return the same dict as agent.run_agent, so eval/run_eval.py can score them the same way.
"""

import asyncio
import json
import os
import sys
import threading
import time
import warnings

from langchain.agents import create_agent
from langchain.agents.middleware import (AgentMiddleware, HumanInTheLoopMiddleware, ModelCallLimitMiddleware,
                                         hook_config)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from .agent import load_system_prompt
from .tools import _hhmm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- tools

def make_tools(noc):
    """One StructuredTool per NocTools tool. Results go back to the model as JSON text, errors included."""
    def wrap(name):
        def run(**kwargs):
            return json.dumps(noc.call(name, kwargs), default=str)
        return run

    return [StructuredTool.from_function(func=wrap(f["name"]), name=f["name"], description=f["description"],
                                         args_schema=f["parameters"], return_direct=f["name"] == "submit_report")
            for f in (s["function"] for s in noc.specs())]


def _parse(content):
    """Tool output as a dict: plain JSON text (in-process) or a list of text blocks (MCP)."""
    if isinstance(content, list):
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    try:
        out = json.loads(content)
    except (TypeError, ValueError):
        return {"result": content}
    return out if isinstance(out, dict) else {"result": out}


# ---------------------------------------------------------------- middleware

class NocMiddleware(AgentMiddleware):
    """Records every tool call (trace, log, count). With enforce=True it also applies agent.py's budget rules.

    LangGraph runs the tool calls of one model turn in parallel (threads for sync tools, tasks for async ones).
    Here they share one simulator and one counter, and order matters (propose_fix before wait_and_observe), so
    each call waits for its turn: the calls run one at a time, in the order the model listed them."""

    def __init__(self, budget, enforce, log=None, max_nudges=3):
        super().__init__()
        self.budget, self.enforce, self.log = budget, enforce, log
        self.n_calls, self.trace, self.nudges, self.max_nudges = 0, [], 0, max_nudges
        self.report = None                                # the submit_report arguments, once it succeeded
        self._cond, self._acond = threading.Condition(), None
        self._turn, self._next = None, 0

    # one call at a time, in the model's order
    def _position(self, request):
        ai = next(m for m in reversed(request.state["messages"]) if isinstance(m, AIMessage))
        ids = tuple(c["id"] for c in ai.tool_calls)
        return ids, ids.index(request.tool_call["id"])

    def _my_turn(self, ids, idx):
        if self._turn != ids:                            # the first call of a new turn to arrive
            self._turn, self._next = ids, 0
        return self._next == idx

    def wrap_tool_call(self, request, handler):
        ids, idx = self._position(request)
        with self._cond:
            self._cond.wait_for(lambda: self._my_turn(ids, idx))
        try:
            refused = self._before(request)
            return self._after(request, refused or handler(request))
        finally:
            with self._cond:
                self._next += 1
                self._cond.notify_all()

    async def awrap_tool_call(self, request, handler):
        if self._acond is None:
            self._acond = asyncio.Condition()
        ids, idx = self._position(request)
        async with self._acond:
            await self._acond.wait_for(lambda: self._my_turn(ids, idx))
        try:
            refused = self._before(request)
            return self._after(request, refused or await handler(request))
        finally:
            async with self._acond:
                self._next += 1
                self._acond.notify_all()

    # the budget rules around each call
    def _before(self, request):
        call = request.tool_call
        if self.enforce and self.n_calls >= self.budget and call["name"] != "submit_report":
            return ToolMessage(json.dumps({"error": "tool budget exhausted; call submit_report now"}),
                               tool_call_id=call["id"], name=call["name"], status="error")
        return None

    def _after(self, request, msg):
        call = request.tool_call
        result = _parse(msg.content)
        if not result.get("error", "").startswith("tool budget exhausted"):
            self.n_calls += 1
        if call["name"] == "submit_report" and result.get("ok"):
            self.report = {"summary": call["args"].get("summary"), "root_causes": call["args"].get("root_causes"),
                           "ignored_signals": call["args"].get("ignored_signals") or []}
        self.trace.append({"tool": call["name"], "args": call["args"], "result": result})
        if self.log:
            self.log(call["name"], call["args"], result)
        if not self.enforce:
            return msg
        result["tool_calls_left"] = max(0, self.budget - self.n_calls)
        return ToolMessage(json.dumps(result, default=str), tool_call_id=call["id"], name=call["name"],
                           status=msg.status, artifact=getattr(msg, "artifact", None))

    # force submit_report once the budget is used
    def _forced(self, request):
        if self.enforce and self.n_calls >= self.budget and self.report is None:
            return request.override(
                tool_choice="submit_report",
                messages=list(request.messages) + [HumanMessage("Tool budget used up. Call submit_report now.")])
        return request

    def wrap_model_call(self, request, handler):
        return handler(self._forced(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._forced(request))

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        last = state["messages"][-1]
        # only a model answer without tool calls; not e.g. the rejection message HumanInTheLoopMiddleware adds
        if not self.enforce or not isinstance(last, AIMessage) or last.tool_calls or self.report is not None:
            return None
        if self.nudges >= self.max_nudges:
            return None
        self.nudges += 1          # the model answered in text: send it back to the tools, as agent.py does
        return {"messages": [HumanMessage("Use the tools. If you are done, call submit_report.")],
                "jump_to": "model"}


# ---------------------------------------------------------------- the agent

def make_model(model, reasoning_effort=None, own_async_client=False):
    """own_async_client: langchain-openai shares one cached async HTTP client per process, which breaks when
    each run has its own event loop (the MCP path: asyncio.run in each eval worker thread). It skips the cache
    when the timeout is not hashable, so an httpx.Timeout gives this model its own client, closed after the run."""
    from langchain_openai import ChatOpenAI
    timeout = 120
    if own_async_client:
        try:
            from langchain_openai._compat import httpx   # the HTTP library langchain-openai itself uses
        except ImportError:
            import httpx
        timeout = httpx.Timeout(120.0)
    kw = {"model": model, "use_responses_api": True, "use_previous_response_id": True,
          "timeout": timeout, "max_retries": 3}
    if reasoning_effort and not model.startswith("gpt-4"):
        kw["reasoning"] = {"effort": reasoning_effort}
    return ChatOpenAI(**kw)


def _build(tools, now, budget, model, reasoning_effort, mode, max_turns, approver, log, chat_model,
           own_async_client=False):
    mw = NocMiddleware(budget, enforce=(mode == "full"), log=log)
    middleware = [ModelCallLimitMiddleware(run_limit=max_turns, exit_behavior="end"), mw]
    extra = {}
    if approver is not None:
        from langgraph.checkpoint.memory import InMemorySaver
        middleware.append(HumanInTheLoopMiddleware(interrupt_on={"propose_fix": True}))
        extra["checkpointer"] = InMemorySaver()       # an interrupt needs somewhere to save the paused run
    llm = chat_model or make_model(model, reasoning_effort, own_async_client)
    agent = create_agent(llm, tools, system_prompt=load_system_prompt(now, budget), middleware=middleware, **extra)
    return agent, mw, llm


def _decisions(out, approver, now):
    decisions = []
    for req in out.interrupts[0].value["action_requests"]:
        a = req["args"]
        ok, note = approver({"t": now, "action": a.get("action"), "target": a.get("target"),
                             "params": a.get("params") or {}, "evidence": a.get("evidence", "")})
        decisions.append({"type": "approve"} if ok else {"type": "reject", "message": note})
    return {"decisions": decisions}


def _result(out, mw, t_start):
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
    ais = [m for m in out.value["messages"] if isinstance(m, AIMessage)]
    for m in ais:
        u = m.usage_metadata or {}
        usage["prompt_tokens"] += u.get("input_tokens", 0)
        usage["completion_tokens"] += u.get("output_tokens", 0)
        usage["cached_tokens"] += (u.get("input_token_details") or {}).get("cache_read", 0) or 0
        usage["reasoning_tokens"] += (u.get("output_token_details") or {}).get("reasoning", 0) or 0
    return {"report": mw.report, "tool_calls": mw.n_calls, "turns": len(ais), "usage": usage,
            "elapsed_s": round(time.time() - t_start, 1), "trace": mw.trace}


def _config(max_turns):
    return {"configurable": {"thread_id": "incident"}, "recursion_limit": 4 * max_turns + 20}


def run_agent_lc(ticket, noc, model, max_tool_calls=15, reasoning_effort=None, mode="full", max_turns=30,
                 approver=None, log=None, chat_model=None):
    """Tools in-process. `model` is an OpenAI model name; `chat_model` (a LangChain chat model) replaces it in
    tests. `approver(proposal) -> (approved, note)` turns on human approval of propose_fix."""
    from langgraph.types import Command
    agent, mw, _ = _build(make_tools(noc), _hhmm(noc.sim.now), max_tool_calls, model, reasoning_effort, mode,
                       max_turns, approver, log, chat_model)
    config, t_start = _config(max_turns), time.time()
    out = agent.invoke({"messages": [HumanMessage(f"Ticket:\n{ticket}")]}, config, version="v2")
    while approver is not None and out.interrupts:
        out = agent.invoke(Command(resume=_decisions(out, approver, _hhmm(noc.sim.now))), config, version="v2")
    res = _result(out, mw, t_start)
    res["proposals"] = noc.proposals
    return res


def mcp_config(*server_args):
    """The MCP client config for mcp_server.py: the same JSON as in the README, with this Python."""
    return {"mcpServers": {"lorawan-noc": {"command": sys.executable,
                                           "args": [os.path.join(HERE, "mcp_server.py"), *server_args]}}}


async def arun_agent_lc_mcp(scenario_id, model, max_tool_calls=15, reasoning_effort=None, mode="full",
                            max_turns=30, approver=None, log=None, chat_model=None, server_args=("--score",)):
    """Tools over MCP: starts mcp_server.py, opens the incident with start_incident (as the harness, so the agent
    gets the same ticket as in-process), then runs the agent on the other tools. The result also has
    `ticket` and `score`: the server scores the run when the report is submitted (--score). If the agent never
    submitted one, the harness submits an empty report to get the score, as score() does with no report."""
    from langchain.mcp import MCPAdapter
    from langgraph.types import Command
    async with MCPAdapter(mcp_config(*server_args)) as adapter:
        tools = await adapter.list_tools()
        for t in tools:
            t.return_direct = t.name == "submit_report"  # end the run at the report, as with the in-process tools
        opened = (await adapter.client.call_tool("start_incident", {"scenario_id": scenario_id})).structured_content
        if "error" in opened:
            raise ValueError(opened["error"])
        agent, mw, llm = _build([t for t in tools if t.name != "start_incident"], opened["now"], max_tool_calls,
                                model, reasoning_effort, mode, max_turns, approver, log, chat_model,
                                own_async_client=True)
        config, t_start = _config(max_turns), time.time()
        out = await agent.ainvoke({"messages": [HumanMessage(f"Ticket:\n{opened['ticket']}")]}, config,
                                  version="v2")
        while approver is not None and out.interrupts:
            out = await agent.ainvoke(Command(resume=_decisions(out, approver, opened["now"])), config,
                                      version="v2")
        res = _result(out, mw, t_start)
        client = getattr(llm, "root_async_client", None)
        if client is not None:
            await client.close()                         # before asyncio.run closes this run's event loop
        done = next((t["result"] for t in reversed(mw.trace) if t["tool"] == "submit_report" and "score" in t["result"]),
                    None)
        if done is None:
            done = (await adapter.client.call_tool(
                "submit_report", {"summary": "(no report)", "root_causes": []})).structured_content
            done["score"]["submitted"] = False
    res["proposals"] = [dict(t["args"], target=t["args"].get("target"), approved=t["result"].get("approved", False))
                        for t in mw.trace if t["tool"] == "propose_fix"]
    res.update(ticket=opened["ticket"], score=done.get("score"))
    return res


def run_agent_lc_mcp(scenario_id, model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # langchain.mcp is in beta and says so once per process
        return asyncio.run(arun_agent_lc_mcp(scenario_id, model, **kw))
