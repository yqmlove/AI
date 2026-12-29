# AI Projects

Three connected projects, built and measured on an 8 GB Apple Silicon Mac.

| Project | What it is | Key results |
|---|---|---|
| [LLM inference serving](llm-inference-serving/README.md) | A local LLM service on vLLM (vllm-metal) with load testing, a FastAPI gateway (API keys, token rate limiting, concurrency cap, metering) and Prometheus + Grafana monitoring | Batching raises throughput 3.6× at the measured optimum of 8 sequences; about 9× Ollama's throughput on the same model; the gateway keeps the engine at its optimum under overload |
| [RAG over LoRaWAN documentation](lorawan-rag/README.md) | Question answering over the AWS IoT Core for LoRaWAN developer guide, generating answers through the gateway above | Hybrid retrieval (BM25 + vectors) plus cross-encoder reranking; answer accuracy 41% → 86% on a 32-question evaluation set, 1.25 s end to end |
| [LoRaWAN network troubleshooting agent](lorawan-noc-agent/README.md) | An LLM agent that works NOC tickets on a simulated LoRaWAN network: metrics and event queries, human-approved fixes, verification by running the network forward; 50 scenarios with single faults, multiple faults and decoys. Tools also served over MCP; the agent also rebuilt in LangChain for comparison | All 50 incidents solved with gpt-6-luna at $0.0009 each, no unsafe changes in 350 runs; two agent-loop changes and one tool fix raised the solve rate from 90% to 100%; the LangChain version matched it (98–100%) |

The RAG project sends every generation request through the inference service's gateway, so the two share authentication, rate limiting and metrics. The agent uses the RAG project's retriever as its documentation tool.
