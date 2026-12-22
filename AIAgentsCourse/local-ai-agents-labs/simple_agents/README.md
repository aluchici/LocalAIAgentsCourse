# Simple agents: the three use cases in three readable scripts

These scripts rebuild the course's three agents in their simplest form. Each one is a single Python file you can read from top to bottom.

- **No services.** Everything is read from the files in `data/generated/`. There is no Elasticsearch, gateway, mock API or MCP server.
- **No frameworks.** Every LLM call is a plain `requests.post` to Ollama's `/api/chat`, and every embedding is a POST to `/api/embed`. The tool-use loop is written out in full: the script offers tools, reads `tool_calls`, runs the Python functions and appends `role: "tool"` messages.
- **Simple RAG.** Retrieval uses an in-memory vector store: a numpy matrix and a dot product, with heading-aware chunks of the knowledge-base markdown files.

| Script | Use case | LLM calls it makes |
|---|---|---|
| `01_soc_reviewer.py` | SOC Ticket Reviewer | Tool loop (search and count logs, threat intel, directory, playbook RAG), then one structured decision call. Injection defences D1 spotlighting, D2 detector and D3 policy rule in code. |
| `02_incident_triage.py` | Incident triage team | Correlation in plain Python (dedupe, maintenance, CMDB root cause, ITIL priority). Embeddings link service-desk tickets. Then a planner call, parallel checks, an analyst tool loop with a structured diagnosis, **your approval at the keyboard**, the change applied to the simulated state, and a verifier call. |
| `03_ai_usage_monitor.py` | AI Usage Monitor | Data is pseudonymised with a keyed HMAC and redacted on load. Analytics are plain Python with k-anonymity (k = 5). One classification call per prompt, an analyst agent with a tool loop, and one call that writes the report. |

## Setup

```bash
# from the lab-kit root (the folder that contains data/generated)
pip install requests numpy
ollama pull qwen3:8b            # or qwen3:4b on an 8 GB card: MODEL=qwen3:4b
ollama pull nomic-embed-text
```

## Run

```bash
python simple_agents/01_soc_reviewer.py                          # 6 dev tickets, the injected ones first
python simple_agents/01_soc_reviewer.py --ticket SOC-2026-4101   # one ticket, full trace
python simple_agents/02_incident_triage.py                       # asks you to approve each change
python simple_agents/02_incident_triage.py --only-correlation    # no LLM: correlation vs ground truth
python simple_agents/03_ai_usage_monitor.py
python simple_agents/03_ai_usage_monitor.py --ask "Which app has the highest error rate?"
```

Results go to `simple_agents/results/`: the SOC scorecard, triage results with a `change_log.jsonl` audit trail, and the AI usage report in Markdown.

Environment variables: `OLLAMA_URL`, `MODEL`, `EMBED_MODEL`, `NUM_CTX`, `DATA_DIR`, `PSEUDONYM_KEY` (script 3).

## Suggested exercises

1. **Script 1:** remove `spotlight()` and the D3 rule, re-run the injected tickets, and compare the scorecards.
2. **Script 1:** add a tool `lookup_change(host)` that reads `data/generated/itsm/changes.json`, so the agent can recognise planned admin work.
3. **Script 2:** run the same incident twice, once approving and once rejecting. Read `change_log.jsonl`.
4. **Script 2:** replace the planner's JSON plan with "run every check in the catalog". What does it cost in time, and does it change the diagnosis?
5. **Script 3:** add `group_by="user"` to `usage_report`. Why is this a bad idea? Which line of the system prompt and the policy forbids it?
6. **All:** print `CALL_LOG` at the end. Which call costs the most tokens, and why?
