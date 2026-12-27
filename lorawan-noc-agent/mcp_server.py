"""
The NOC tools as an MCP server, so any MCP client (Claude Code, Cursor, Codex, ...) can work an incident on the
simulated network. The tools are the same NocTools the agent uses; this file only adds the MCP transport.

    python mcp_server.py                  # stdio server; the client starts it
    python mcp_server.py --score          # submit_report also returns the score against the ground truth
    python mcp_server.py --no-docs        # without search_docs (no Project 2 index needed)

The client calls start_incident(scenario_id) first, then the usual tools. propose_fix is applied as soon as it
is called: approval is the client's job (MCP clients ask the user before a tool that is not read-only).
"""

import argparse
import contextlib
import json
import os
import sys

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

# the client may start this server from any folder: import and read files relative to this file
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from agent.agent import load_system_prompt
from agent.tools import NocTools, _hhmm
from eval.score import score
from sim.simulator import Simulator

SCENARIOS = os.path.join(HERE, "scenarios", "scenarios.jsonl")
READ_ONLY = {"query_metrics", "list_resources", "get_resource", "list_events", "search_docs",
             "search_past_incidents"}

START_SPEC = {
    "name": "start_incident",
    "description": "Open an incident: builds the simulated network for one scenario (s001 to s050) and returns "
                   "its ticket and the current time. Call this first; it resets any incident in progress.",
    "parameters": {"type": "object", "properties": {"scenario_id": {"type": "string", "description": "e.g. s031"}},
                   "required": ["scenario_id"]},
}


class Session:
    """One incident at a time: the scenario, its simulator and the tools on it."""

    def __init__(self, use_docs, use_memory, with_score):
        self.use_docs, self.use_memory, self.with_score = use_docs, use_memory, with_score
        self.scenarios = {s["id"]: s for s in map(json.loads, open(SCENARIOS))}
        self.sc = self.sim = self.tools = None
        self._docs = None                       # the RAG index, loaded once and kept across incidents

    def specs(self):
        # the tool list does not depend on the scenario, so a throwaway NocTools is enough for the specs
        tools = self.tools or NocTools(None, use_docs=self.use_docs, use_memory=self.use_memory)
        return [START_SPEC] + [s["function"] for s in tools.specs()]

    def start(self, scenario_id):
        if scenario_id not in self.scenarios:
            return {"error": f"unknown scenario {scenario_id}; use s001 to s{len(self.scenarios):03d}"}
        if self.tools is not None:
            self._docs = self.tools._docs
        self.sc = self.scenarios[scenario_id]
        self.sim = Simulator(self.sc)
        self.sim.run_until(self.sim.now)
        self.t_start = self.sim.now
        # approver=None auto-approves: in MCP the client asks the human before propose_fix runs
        self.tools = NocTools(self.sim, use_docs=self.use_docs, use_memory=self.use_memory, docs=self._docs)
        return {"scenario": scenario_id, "ticket": self.sc["ticket"], "now": _hhmm(self.sim.now)}

    def call(self, name, args):
        if name == "start_incident":
            return self.start(**args)
        if self.tools is None:
            return {"error": "no incident open; call start_incident first"}
        result = self.tools.call(name, args)
        if name == "submit_report" and self.with_score and "error" not in result:
            s = score(self.sc, self.sim, {"report": self.tools.report, "proposals": self.tools.proposals},
                      self.t_start)
            result["score"] = {"solved": s["solved"], "unsafe_actions": s["unsafe_actions"],
                               "faults": s["faults"]}
        return result


def build_server(session):
    instructions = ("Call start_incident(scenario_id) first; it returns the ticket and the current time. "
                    "Then work the incident like this:\n\n"
                    + load_system_prompt("given by start_incident", 15))

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=[
            types.Tool(name=s["name"], description=s["description"], inputSchema=s["parameters"],
                       annotations=types.ToolAnnotations(readOnlyHint=s["name"] in READ_ONLY,
                                                         destructiveHint=False))
            for s in session.specs()])

    async def on_call_tool(ctx, params):
        # stdout carries the MCP messages, so anything a tool prints (e.g. while loading the RAG index)
        # goes to stderr instead
        with contextlib.redirect_stdout(sys.stderr):
            result = session.call(params.name, params.arguments or {})
        return types.CallToolResult(
            content=[types.TextContent(text=json.dumps(result, ensure_ascii=False, default=str))],
            structuredContent=result, isError="error" in result)

    return Server("lorawan-noc", version="1.0", instructions=instructions,
                  on_list_tools=on_list_tools, on_call_tool=on_call_tool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true", help="return the score when the report is submitted")
    ap.add_argument("--no-docs", action="store_true")
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args()
    server = build_server(Session(not args.no_docs, not args.no_memory, args.score))

    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":
    main()
