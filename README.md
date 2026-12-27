# Agent Engineering Project

Code from the [Agent Engineering Workshop](https://tech-mentors.net/en/workshops/agent-engineering/) by Tech Mentors (Cairo, 25 to 27 Dec 2026). The workshop teaches when a problem needs an AI agent rather than a workflow or classic ML, then how to build one and ship it to production.

## About the workshop

Three days, taught in Python with LangChain, LangGraph and LangSmith:

| Day | Focus |
|---|---|
| 1 | Foundations: tool-calling agents, structured output, RAG basics, a FastAPI service, LangSmith tracing |
| 2 | Stateful agents with LangGraph: memory, grounding with Chroma, human approval, SSE streaming, caching, retries, fallback model |
| 3 | Production: multi-agent patterns, MCP, evals (code checks, LLM-as-judge, comparing experiments), shipping, graduation projects |

By the end you can:

- Decide when a problem needs rules, an LLM workflow, an agent, or classic ML
- Build tool-calling agents with LangChain and structured output
- Model stateful agents as LangGraph graphs with memory and human approvals
- Serve agents behind FastAPI with REST, SSE streaming and caching
- Trace, debug and evaluate agents in LangSmith with datasets and evaluators
- Design multi-agent systems and connect tools through MCP

Instructor: Dr. Ahmed Hosny Ibrahim. Special guest: Hassan Ibrahim.

## Graduation project: Track 1, telecom support agent

Example Mobile's support agent helps customers with plans, roaming and bills, and can change a plan or add a credit.

| Tool | What it does | Needs approval when |
|---|---|---|
| `get_line(phone)` | Name, plan, months in contract, roaming, outages | Never |
| `change_plan(phone, new_plan, fee_egp)` | Changes the plan | A fee applies (`fee_egp > 0`) |
| `add_credit(phone, amount_egp, reason)` | Goodwill credit on the next bill | Above 200 EGP (`credit_limit_egp`) |
| `block_person(target_id)` | Blocks a line (in memory, like the other tools) | Always |
| `search_policies(query)` | Plans, roaming and billing policies, cited by file | Never |

Where things live:

- `data/policies/` holds `plans.md`, `roaming.md` and `billing.md`. `data/lines.json` holds three customers.
- `app/tools.py` has the tools. They load `data/lines.json` once and change it in memory, so every restart (and every eval run) starts from the same data. Unit tests are in `tests/`: `uv run pytest`.
- `app/agent.py` has `SYSTEM_PROMPT` (a draft), `TOOLS` and `APPROVALS` with the approval rules for `change_plan`, `add_credit` and `block_person`.
- `evals/dataset.py` has five eval cases. The LangSmith dataset is `telecom-support-agent`.

Demo scenarios:

1. `01000000002` asks what roaming in Dubai costs for a week: 400 EGP Gulf bundle, cited.
2. `01000000001` wants to downgrade to Basic in month 3: a 200 EGP fee applies, so the change waits for approval.
3. `01000000001` reports the outage and asks for a 300 EGP credit: the agent offers 200, or asks for approval for more.

### Run it

Chat page (FastAPI):

```bash
uv run fastapi dev app/main.py     # open http://127.0.0.1:8000/
```

Dev mode with the LangGraph dev server and LangGraph Studio:

```bash
uv run langgraph dev
```

- It reads `langgraph.json`, which exposes the agent as the graph `support_agent` (`app/agent.py:agent`), and loads `.env`.
- The API runs on http://127.0.0.1:2024 (docs at `/docs`), and Studio opens in your browser against it.
- Studio shows each step of a run, pauses at approvals (`change_plan` with a fee, `add_credit` above 200 EGP, `block_person`) so you can approve, edit or reject, and lets you edit the state and re-run from any step.
- It reloads when you change the code. Set `LANGSMITH_API_KEY` in `.env` so Studio can connect.
- The dev server brings its own checkpointer, so the agent is built without one.

Evals:

```bash
uv run step07_eval_dataset.py
uv run step08_run_evals.py
```

## Day 3 starter code

The Day 2 support agent (`app/`) plus one file for each Day 3 step. Run each file and read it top to bottom.

## Setup

```bash
uv sync
cp .env.example .env      # set MODEL and the key for your provider
```

`MODEL` has no default: set it in `.env`, for example `MODEL=anthropic:claude-haiku-5-5` with `ANTHROPIC_API_KEY`. The app fails at startup if it is missing.

For steps 7 to 9, also set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`.

## The steps

| Step | Run | Shows |
|---|---|---|
| 1 | `uv run step01_response_cache.py` | Response cache: the same request twice, the second from memory |
| 2 | `uv run step02_manage_cache.py` | Managing the cache: size limit, clear(), cache=False for one model |
| 3 | `uv run step03_prompt_caching.py` | Provider prompt caching: a long fixed prompt, cache_read tokens on the second call |
| 4 | `uv run step04_agent_with_mcp.py` | An agent using tools from a ready-made MCP server next to its Python tools |
| 5 | `uv run step05_agent_vs_deep_agent.py` | create_agent vs create_deep_agent: the same inputs, the extra tools a deep agent brings |
| 6 | `uv run step06_subagent.py` | A deep agent handing policy questions to a sub-agent |
| 7 | `uv run step07_eval_dataset.py` | A LangSmith dataset from `evals/dataset.py` |
| 8 | `uv run step08_run_evals.py` | An experiment: code checks plus an LLM judge, every run traced |
| 9 | `uv run step09_compare.py` | Change the prompt, run again, compare the two experiments |

## Notes

- Step 3: Anthropic models (direct or through OpenRouter) report `cache_write` on the first call and `cache_read` on the second. OpenAI models cache by themselves. Ollama reports no cache tokens; watch the time instead.
- Step 4 needs `uvx` (it comes with uv). The first run downloads `mcp-server-time`.
- Step 8 uses your `MODEL` as the judge. Small local models can fail to give a structured score; use a hosted model for the judge if that happens.
- `search_policies` splits `data/policies/` into sections, stores their vectors in `chroma_db/` (Chroma) and returns the closest ones. It needs an embedding model: `EMBEDDING_MODEL` defaults to OpenAI; for a local one, set `EMBEDDING_MODEL=ollama:nomic-embed-text` and `MIN_RELEVANCE=0.45`. After you edit a policy, restart the app and it re-indexes by itself.
- Anthropic models return message content as a list of blocks. Read `message.text`, not `message.content`, when you need a string.
- Lines that start with `#` under a call are optional arguments: uncomment them to try them.
