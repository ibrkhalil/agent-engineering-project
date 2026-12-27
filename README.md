# Day 3 project: one agent, nine steps

The Day 2 support agent (`app/`) plus one file for each Day 3 step. Run each file and read it top to bottom.

## Setup

```bash
uv sync
cp .env.example .env      # set MODEL and the key for your provider
```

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
- Lines that start with `#` under a call are optional arguments: uncomment them to try them.
