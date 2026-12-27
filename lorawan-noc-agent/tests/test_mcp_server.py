"""
End-to-end test of mcp_server.py over the MCP protocol (stdio), with a scripted client instead of a model:
it starts the server as a subprocess, lists the tools, and works scenario s031 (two faults) to a solved score.
No API calls.

    python -m tests.test_mcp_server
"""

import json
import os
import sys

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


async def main():
    server = StdioServerParameters(command=sys.executable,
                                   args=[os.path.join(HERE, "mcp_server.py"), "--score", "--no-docs"])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print("server:", init.server_info.name, "| instructions:", len(init.instructions or ""), "chars")
            assert "start_incident" in init.instructions

            tools = {t.name: t for t in (await session.list_tools()).tools}
            print("tools:", ", ".join(tools))
            assert tools["query_metrics"].annotations.read_only_hint is True
            assert tools["propose_fix"].annotations.read_only_hint is False

            async def call(name, args):
                r = await session.call_tool(name, args)
                out = json.loads(r.content[0].text)
                print(f"- {name}({json.dumps(args)[:80]}) -> {json.dumps(out)[:110]}")
                return r, out

            r, out = await call("query_metrics", {"metric": "uplinks", "start": "17:00", "end": "18:00"})
            assert r.is_error and "start_incident" in out["error"]           # no incident open yet

            _, out = await call("start_incident", {"scenario_id": "s031"})
            assert out["now"] == "18:00" and "Cold Storage" in out["ticket"]

            _, out = await call("query_metrics", {"metric": "receptions", "start": "13:00", "end": "18:00",
                                                  "group_by": "gateway", "site": "Cold Storage"})
            r, out = await call("propose_fix", {"action": "set_gateway_subbands", "target": "Cold Storage",
                                                "params": {"subbands": [2]}, "evidence": "test"})
            assert r.is_error                                                   # a site is not a gateway id

            await call("propose_fix", {"action": "set_gateway_subbands", "target": "gw-302",
                                       "params": {"subbands": [2]}, "evidence": "subband changed at 12:38"})
            await call("propose_fix", {"action": "dispatch_field_technician", "target": "gw-501",
                                       "evidence": "backhaul down since 12:33"})
            await call("wait_and_observe", {"minutes": 45})
            _, out = await call("submit_report", {"summary": "two faults fixed", "root_causes": [
                {"target": "gw-302", "fix_action": "set_gateway_subbands", "explanation": "wrong subband"},
                {"target": "gw-501", "fix_action": "dispatch_field_technician", "explanation": "backhaul"}]})
            print("score:", out["score"])
            assert out["score"]["solved"] is True and out["score"]["unsafe_actions"] == 0
    print("\nALL OK")


if __name__ == "__main__":
    anyio.run(main)
