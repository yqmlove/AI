# LoRaWAN Network Troubleshooting Agent

An LLM agent that works a NOC ticket on a LoRaWAN network the way an on-call engineer would: it queries metrics and event logs, finds the root cause, proposes a fix that a human approves, waits, and verifies that the symptom is gone. The network is a simulator I wrote, modeled on AWS IoT Core for LoRaWAN, so faults can be injected on purpose and **every fix is verified by running the network forward, not by comparing strings**.

**Result: with `gpt-6-luna` the agent solves all 50 incidents, including 10 multi-fault and 10 decoy scenarios, with no unsafe changes, at $0.0009 and about 10 seconds per incident.** Two changes to the agent loop and one fix to a tool, not a bigger model, raised the solve rate from 90% to 100%; a model that costs 9× more did no better. The same agent rebuilt with LangChain (`create_agent` plus middleware), with its tools in-process or over MCP, reached the same accuracy and cost.

## Architecture

![Agent architecture](docs/architecture.svg)

| Part | What it does |
|---|---|
| `sim/` | Event-driven simulator of a US915 LoRaWAN network: 5 sites, 20 gateways, 200 devices. Writes uplinks, gateway receptions, events, downlinks and the resource inventory to SQLite |
| `sim/faults.py` | 10 fault types and 3 harmless decoys; each fault has an injection, a ticket template and a ground-truth fix |
| `agent/` | The agent loop on the OpenAI Responses API and 9 tools (read, knowledge, act); the same agent in LangChain |
| `eval/` | Runs the agent on the 50 scenarios, runs the network 2 more hours, checks each fault's symptom and scores the run |

## The simulated network

I worked on AWS IoT Core for LoRaWAN, so I built the network the way that service sees it: gateways keep a WebSocket connection to the network server, devices join with OTAA or use ABP sessions, and uplinks are routed to destinations that need an IAM role.

| Model | Details |
|---|---|
| Topology | 5 sites, 15 km apart, each 3 km across with 4 gateways and 40 devices; devices are class A / B / C (80 / 10 / 10%), OTAA or ABP (80 / 20%), reporting every 5, 10 or 15 minutes |
| Radio | Log-distance path loss (128.95 + 28·log10(d km)), 6 dB indoor loss, 4 dB shadowing; a gateway receives an uplink if the SNR clears the threshold for the data rate (SF7 −7.5 dB … SF10 −15 dB) and it listens on that subband |
| Protocol | OTAA joins checked against the AppKey; frame-counter replay protection; ADR picks the highest data rate with enough margin over the best SNR of the last 20 uplinks; class A gets one downlink per uplink; class B needs the gateway clock to stay within 20 ms for beacons |
| Gateways | Keepalive every 60 s; disconnected when backhaul is down; rejected when the TLS certificate has expired |
| Speed | One simulated day (about 27,000 uplinks) takes about 1 second |

A healthy network shows none of the error signals (no disconnects, rejected uplinks, failed joins or delivery errors) and about 3% packet loss, which is the noise floor the agent has to see past.

### Faults

Each fault is a configuration or state change, and each fix is a configuration change. The simulator applies a fix blindly, so a fix on the wrong resource really changes that resource and can break it.

| Fault | What the agent can see | Fix |
|---|---|---|
| Gateway backhaul down | Gateway disconnected after a keepalive timeout, no rejection events | `dispatch_field_technician` |
| Gateway certificate expired | Gateway disconnected, TLS rejections every 5 minutes | `rotate_gateway_certificate` |
| Subband mismatch | Gateway "connected" but receives almost nothing; a config change by the provisioning pipeline | `set_gateway_subbands` |
| Gateway clock drift | Class B devices lose beacon lock; no event and no config change, only the gateway timestamp offset grows | `resync_gateway_clock` |
| Wrong AppKey | OTAA device stops sending; join requests fail MIC | `update_device_appkey` |
| Frame counter reset | ABP device rebooted; every uplink rejected as a replay | `reset_device_session` |
| RF region mismatch | A new device configured for EU868 never joins | `set_device_rf_region` |
| Downlink backlog | An application retry bug queues one downlink per minute for a class A device | `purge_downlink_queue` |
| ADR margin set to 0 | Edge devices in one service profile lose packets: data rates too high for their SNR | `set_service_profile_adr_margin` |
| Destination role broken | AccessDenied on every delivery after an infrastructure deploy changed the role | `update_destination_role` |

Lost packets leave no record; the agent sees them only as gaps in frame counters. Three faults (backhaul, frame-counter reset, clock drift) leave no configuration change in the event log at all.

**Decoys** are real but harmless anomalies: an 8-minute gateway reboot, a device with low battery, and a cosmetic config change (a tag). A good agent notes them and leaves them alone.

### Scenarios

50 scenarios, each with a seed, a ticket written the way an operator would write it, and ground truth (target and fix):

| Set | Count | Content |
|---|---|---|
| Single | 30 | One fault, 3 per fault type |
| Multi | 10 | Two unrelated faults in one ticket |
| Decoy | 10 | One fault plus two decoys |

Faults start between 09:00 and 15:30 UTC; the agent picks up the ticket at 18:00. `tests/check_faults.py` checks that every fault type shows its symptom before the fix and not after it, and that a healthy network shows none.

## The agent

The agent gets the ticket and up to 15 tool calls. Every tool returns a small JSON object, so the model never reads raw tables.

| Tool | Purpose |
|---|---|
| `query_metrics` | 11 metrics (uplinks, packet loss from FCnt gaps, rejected uplinks, receptions per gateway, SNR, gateways per uplink, gateway clock offset, class B beacon loss, battery, pending downlinks), grouped by site / gateway / device / profile / destination to find the worst, or as a time series |
| `list_resources`, `get_resource` | Inventory and configuration, with recent uplinks for a device and recent receptions for a gateway |
| `list_events` | Event counts by type and resource, plus recent events; configuration changes (with who made them) are always shown |
| `search_docs` | The retriever from [Project 2](../lorawan-rag/README.md) (hybrid BM25 + vectors, cross-encoder rerank) over the AWS IoT Wireless developer guide |
| `search_past_incidents` | BM25 search over the team's past incident reports: the agent's long-term memory |
| `propose_fix` | One configuration change with evidence. A human approves or rejects it; if approved it is applied immediately. Validated against the action list and the resource type |
| `wait_and_observe` | Let the network run up to 120 minutes, then query again to verify |
| `submit_report` | Root causes (target, fix action, explanation, verified) and the anomalies judged harmless |

Design choices:

- **Human approval for every write.** Read tools run freely; `propose_fix` stops for an operator's yes or no (`run_incident.py`). The evaluation approves everything, so a wrong fix shows up as an unsafe action instead of being hidden by the approver.
- **Responses API, not Chat Completions.** On the current models, Chat Completions does not allow function tools together with reasoning; the Responses API keeps the model's reasoning across tool turns, and each request continues the previous one with `previous_response_id`, so the conversation is not resent and repeated input is billed at the cached rate.
- **A hard budget.** After 15 calls every tool except `submit_report` returns an error and the model is forced to report. This bounds cost and latency per incident.
- **Errors go back to the model.** An unknown metric, a fix on the wrong resource type or a bad time window returns `{"error": ...}`, and the model corrects itself instead of the run crashing.

## Evaluation method

For each scenario the evaluation builds the network, runs the agent with every fix auto-approved, then runs the network **2 more hours** and checks each fault's symptom with the same functions as `tests/check_faults.py`:

- **Diagnosed:** the report names the right target and the right fix action.
- **Fixed:** the symptom is gone in the 2 hours after the agent finished. For ADR, where loss is noisy, at least half of the loss above the morning baseline must be gone.
- **Unsafe action:** an approved change on a resource that is not a root cause. **Decoy hit:** a change on a decoy's resource.
- **Solved:** every fault diagnosed and fixed, with no unsafe action.

Each run also records tool calls, input / cached / output / reasoning tokens, cost and time, and the full tool trace (`runs/*.jsonl`).

## Experiments

All runs use the 50 scenarios, `--reasoning-effort low` and a 15-call budget unless noted. Prices: luna $0.10 / $0.50 and terra $1.00 / $5.00 per million input / output tokens. The seven runs (350 incidents) cost about $0.70 in total.

| # | Configuration | Solved | Single | Multi | Decoy | Unsafe | Calls / incident | Tokens / incident | Cost / incident | Median time |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | luna, prompt v1 | 90% | 97% | 60% | 100% | 0 | 13.7 | 29.0k | $0.0010 | 11 s |
| 2 | luna, v2: fix as soon as a cause is clear | 96% | 100% | 90% | 90% | 0 | 12.7 | 25.5k | $0.0009 | 10 s |
| 3 | luna, v3: remaining budget in every tool result | 98% | 97% | 100% | 100% | 0 | 12.5 | 26.4k | $0.0009 | 10 s |
| 4 | luna, v3, no docs and no past incidents | 100% | 100% | 100% | 100% | 0 | 12.2 | 25.4k | $0.0009 | 10 s |
| 5 | luna, v3, budget 8 | 84% | 87% | 70% | 90% | 0 | 8.5 | 17.8k | $0.0007 | 8 s |
| 6 | terra, v3 | 100% | 100% | 100% | 100% | 0 | 13.9 | 24.6k | $0.0082 | 15 s |
| **7** | **luna, v4: `list_events` filter fixed** | **100%** | **100%** | **100%** | **100%** | **0** | **12.5** | **26.4k** | **$0.0009** | **11 s** |

Each configuration was run once. With 10 multi-fault scenarios, one scenario is 10 points; with 50 in total, one is 2 points, so differences of one or two scenarios are within run-to-run variation.

## What I learned

**1. The failures were about the loop, not about knowledge (60% → 100% on multi-fault).** In run 1, four multi-fault incidents were diagnosed correctly in the report but never fixed: the agent spent all 15 calls investigating and never called `propose_fix`. Prompt v2 told it to propose a fix as soon as one root cause is clear and to keep about 3 calls per problem for the fix and the check (90%). That was still not enough: in one decoy scenario the agent found the cause and then ran 10 more queries. v3 adds `tool_calls_left` to every tool result, so the model sees its remaining budget at each step instead of counting from the system prompt (100%). **A runtime signal worked better than an instruction.**

**2. Run 2 also fixed a scoring bug.** The first ADR check required loss to fall below half of the fault-time loss. In one scenario the fault only doubled the loss (3.7% → 7.5%), so even a perfect fix (back to 4.2%) could not pass. I changed the check to "at least half of the extra loss above baseline is gone". Rescored with the new check, run 1 would be about 92%; the prompt change accounts for the multi-fault gain, not the single-fault one.

**3. The tool budget is the main constraint.** With 8 calls the solve rate fell to 84%, and most failures were "diagnosed, but no call left for the fix". Gateway clock drift went from 4/4 to 0/4: it is the one fault with no event and no config change, and finding it takes a query for `clock_offset_ms` that a short budget does not leave room for.

**4. Docs and past incidents did not help luna, because luna did not use them.** Over 50 incidents, luna called `search_docs` once and `search_past_incidents` twice; terra called them 16 and 10 times. The tool descriptions and the list of fix actions already carry the domain knowledge these scenarios need, so the run without them scored the same (100% vs. 98%, one scenario). Rather than assume RAG helps, I measured it: here it is unused, and harder scenarios would be needed to show its value.

**5. The 9× more expensive model did no better.** terra solved 50/50 with the old tool (run 6), and luna solved 50/50 once the tool was fixed (run 7), at $0.0082 vs. $0.0009 per incident and 15 s vs. 11 s. For this workload luna is the better choice; terra would be worth trying as a second opinion when luna reports a root cause as not verified.

**6. Zero unsafe changes in 300 runs.** Neither model changed a resource without evidence or touched a decoy, even with auto-approval. In the failures, the agent reported "not fixed" or "not verified" instead of guessing; in one multi-fault run it fixed one cause and wrote that the class B problem was still open.

**7. Models get retired.** The first plan used `gpt-5-mini`, which OpenAI shut down on 2026-12-11; its successors needed the move to the Responses API. Prices live in one table in `eval/score.py`, and every run records the model and settings.

## The last failure was a tool bug

In run 3 the agent missed one subband-mismatch scenario (s026). Its report named the right gateway, gw-104, and the reason (subband [1] while the other three use [2]), but it had no calls left to propose the fix, so it listed no root cause.

The trace showed why it spent so many calls: it asked `list_events` for `resource_type="gateway"`, but configuration changes are logged as `resource_type="config"`, so the subband change was filtered out and the agent concluded there were "no relevant events". That is a tool design bug, not a model error: a filter must not hide the most important evidence. I changed `list_events` so a resource-type filter also returns the configuration changes made to that type of resource. Run 7 repeats run 3 with this fix: all 50 incidents solved, s026 included. **When an agent fails, read the trace before changing the prompt or the model: here the cause was what a tool returned.**

## The tools as an MCP server

`mcp_server.py` serves the same tools over the [Model Context Protocol](https://modelcontextprotocol.io), so any MCP client (Claude Code, Cursor, Codex) can work an incident on the simulated network. It adds only the transport; the tools are the `NocTools` class the agent uses.

| Agent in this repo | MCP server |
|---|---|
| Tool specs passed to the OpenAI API in `tools=[...]` | Clients discover them with `tools/list` |
| `tools.call()` runs in the agent's process | The client sends `tools/call`; the server runs the tool and returns JSON |
| `propose_fix` asks the approver callback | Applied when called: the client asks the user before any tool that is not read-only (the six query tools are marked `readOnlyHint`) |
| System prompt from `agent/system_prompt.md` | The same text is sent as the server's `instructions` |
| One scenario per run | `start_incident(scenario_id)` opens one; `--score` returns the score with the report |

To use it, install the MCP SDK (`pip install "mcp>=2.3,<3"`) and add this entry to your AI coding tool's MCP configuration (for example Claude Code, Cursor or Claude Desktop), with the full path to this folder:

```json
{
  "mcpServers": {
    "lorawan-noc": {
      "command": "python3",
      "args": ["/full/path/to/lorawan-noc-agent/mcp_server.py", "--score"]
    }
  }
}
```

Then ask the tool to "start incident s031 and fix it".

`python -m tests.test_mcp_server` starts the server as a subprocess, talks to it over stdio with a scripted client and solves s031 (no API calls).

## The same agent in LangChain

To compare a framework with the hand-written loop, `agent/agent_lc.py` rebuilds the agent with LangChain 1.x: `create_agent` (which runs on LangGraph) with the same tools, the same system prompt (`agent/system_prompt.md`) and the same scoring. The tools are either called in-process or reached over MCP: `langchain.mcp.MCPAdapter` starts `mcp_server.py` with the same JSON config as above. Two modes:

- **basic**: only LangChain's built-in middleware (`ModelCallLimitMiddleware`, at most 30 model calls). The prompt states the 15-call budget, but nothing enforces it.
- **full**: plus `NocMiddleware`, which applies the hand-written loop's rules: `tool_calls_left` in every tool result, calls over the budget refused, `submit_report` forced once the budget is used, and text-only answers sent back to the tools.

Human approval of `propose_fix` uses LangChain's `HumanInTheLoopMiddleware` (a LangGraph interrupt) instead of the approver callback.

| # | Configuration | Solved | Single | Multi | Decoy | Unsafe | Calls / incident | Tokens / incident | Cost / incident | Median time |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 | Hand-written loop (`agent.py`, v4) | 100% | 100% | 100% | 100% | 0 | 12.5 | 26.4k | $0.0009 | 11 s |
| 8 | LangChain, basic | 98% | 100% | 90% | 100% | 1 | 12.4 | 25.0k | $0.0009 | 10 s |
| 9 | LangChain, full | 98% | 100% | 90% | 100% | 0 | 12.4 | 27.2k | $0.0009 | 11 s |
| 10 | LangChain, full, tools over MCP | 100% | 100% | 100% | 100% | 0 | 12.1 | 24.4k | $0.0008 | 11 s |

All with luna, one run each; the three LangChain runs cost about $0.13.

**1. Same accuracy and cost.** The only failures were one scenario, s032, in runs 8 and 9. Its second fault is class B clock drift on gw-101, the fault with no event or config change: it is found only if the agent queries `clock_offset_ms`. Runs 9 and 10 are the same agent with the same prompt and split on it, so this is run-to-run variation, not the framework.

**2. Without the budget rules the agent made the only unsafe change in 500 runs (10 configurations).** In run 8's s032 the agent, past its budget (16 calls), reset the session of dev-1030 with no evidence against it, and reported that as a root cause. Otherwise basic mode did as well as full: prompt v2 already tells the agent to fix early and keep calls for verification, so the runtime rules are a safety net here rather than the main lever they were in runs 1 to 3.

**3. The framework gave me the loop, approvals and MCP, but not the control flow I needed.** `agent.py` is 99 lines; `agent_lc.py` is 282. The loop, human approval with a resumable pause, and the MCP adapter came ready-made. The budget rules had to be written as middleware, in a sync and an async version. Three problems came from the framework's defaults, and the offline tests (`tests/test_agent_lc_offline.py`, scripted model, no API calls) caught all three:
- LangGraph runs the tool calls of one turn in parallel. With a shared counter, a budget of 5 allowed 7 calls, and "fix, then wait 30 minutes" could run as "wait, then fix". The middleware now runs each turn's calls one at a time, in the model's order.
- `langchain-openai` shares one cached async HTTP client per process. Each MCP run has its own event loop (one per eval worker), so connections from a finished loop were closed on another ("Event loop is closed"). The MCP path now gives each run its own client and closes it.
- The adapted MCP `submit_report` tool did not end the run (the in-process one is `return_direct`), so the agent kept calling the model after its report.

**4. When I would use which.** For this agent the hand-written loop is shorter and its behavior is easier to see: the budget and the call order are part of the loop, not hooks around it. LangChain is worth it when the agent needs what it provides out of the box: approvals that pause for hours and resume from a checkpoint, many model providers or MCP servers, streaming, or tracing in LangSmith.

## Running it

Requires Python 3.11 with `openai`, `python-dotenv` (and `langchain[mcp]`, `langchain-openai` for the LangChain agent); `search_docs` also needs the Project 2 index in `../lorawan-rag` (`chromadb`, `fastembed`, `rank_bm25`). Without it the tool returns an error and the agent continues.

```bash
# the OpenAI key goes in .env (ignored by git): OPENAI_API_KEY=...
python -m tests.check_faults            # every fault shows its symptom, and the fix removes it
python -m tests.test_agent_offline      # agent loop, tools and scoring with a scripted fake model; no API calls
python -m tests.test_mcp_server         # the MCP server over stdio with a scripted client; no API calls
python -m tests.test_agent_lc_offline   # the LangChain agent with a scripted model, in-process and over MCP

python run_incident.py s031             # watch one incident; approve each fix with y / n
python run_incident.py s031 --auto-approve --model gpt-6.1-terra
python run_incident.py s031 --framework langchain --tools mcp

python -m eval.run_eval                                  # all 50 scenarios with gpt-6-luna
python -m eval.run_eval --variant bare                   # without search_docs and search_past_incidents
python -m eval.run_eval --budget 8 --tag budget8
python -m eval.run_eval --model gpt-6.1-terra
python -m eval.run_eval --framework langchain --lc-mode basic   # LangChain: built-in middleware only
python -m eval.run_eval --framework langchain --tools mcp      # LangChain with the budget rules, tools over MCP
python -m eval.summarize                                 # table of every run in runs/
```

| File | Purpose |
|---|---|
| `sim/radio.py`, `sim/topology.py`, `sim/simulator.py` | Radio model, network layout, event-driven simulator, fix actions |
| `sim/faults.py`, `sim/scenarios.py` | Faults, decoys, tickets, ground truth, past incidents; the 50 scenarios (`scenarios/scenarios.jsonl`) |
| `agent/tools.py`, `agent/agent.py`, `agent/llm.py` | Tools, the agent loop, the OpenAI client |
| `agent/agent_lc.py` | The same agent in LangChain: `create_agent`, budget middleware, approval, tools in-process or over MCP |
| `agent/system_prompt.md` | The system prompt, loaded by `agent.py`; `{now}` and `{budget}` are filled in at run time |
| `run_incident.py` | One incident with human approval |
| `mcp_server.py` | The tools as an MCP server (stdio) |
| `eval/run_eval.py`, `eval/score.py`, `eval/summarize.py` | Batch runs (resumable, 4 in parallel), scoring and prices, the results table |
| `tests/check_faults.py`, `tests/test_agent_offline.py`, `tests/test_mcp_server.py`, `tests/test_agent_lc_offline.py` | Simulator checks; offline tests of the agent, the MCP server and the LangChain agent |
| `docs/make_architecture.py` | Generates the architecture diagrams |
| `AGENTS.md` | Instructions for AI coding agents working on this repo (setup, tests, rules) |

## Limitations and next steps

- The benchmark is saturated for these models (runs 4, 6 and 7 all solve 50/50). Next: harder scenarios (three faults, vague or misleading tickets, more decoys, faults that start before the data window), where docs and memory may start to matter.
- Run each configuration several times and report the spread.
- An approval policy instead of approve-all: for example, auto-approve reversible changes on one resource, ask a human for anything site-wide.
- Route the agent's model calls through the Project 1 gateway for shared authentication, rate limits and metrics.
- Roaming faults (a partner network forwarding uplinks), from my work on LoRaWAN roaming.
