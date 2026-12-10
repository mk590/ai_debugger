# Changelog

All notable changes to this project. Newest first.

## [Unreleased]

### Added
- `APPROACH.md`: new entry with the diagnose loop, parsedout node and routing edge from the user's draft.
- LEARNING.md: review of the diagnose / parsedout / edge1 draft (Python, LLM calls, LangGraph).
- `APPROACH.md`: new entry splitting the diagnosis node into a tool-calling
  node and a structured-output node.
- LEARNING.md: why `bind_tools` and `with_structured_output` can't be chained,
  and the two-node pattern.
- `APPROACH.md`: the approach as the user stated it in chat. Entries are added
  at the top. Previous content was removed because it was not user-stated.
- LEARNING.md: parallel branches and joins, provider tool-call pairing.
- `main.ipynb`: the plain-text state notes are now pydantic models,
  `DebuggerState` and `TestCase`, with defaults, descriptions and limits
  (confidence 0–1, diagnosis counter ≤ 5, repair counter ≤ 10).
- `DebuggerState.messages` field with the `add_messages` reducer, needed by `ToolNode`.
- `execute_code` LangChain tool in `tool_judge.py`. It wraps `code_execute`
  and hides `api_key`, `base_url` and the raw response from the agent.
- `generate_testcases` LangChain tool in `tool_testcase.py`. It wraps
  `generate_verified_testcases`. The agent passes the generator as code, which
  runs in the sandbox, not locally.
- Both tools use `@tool(parse_docstring=True)`, so each argument's docstring
  description reaches the model.
- `CHANGELOG.md`, `CLAUDE.md` (project context) and `LEARNING.md`.

### Changed
- `tool_testcase.py`: `BASE_URL` is now `https://api.onlinecompiler.io/api/judge0`
  (the Judge0-compatible API). The batch cap is now 20, the API's maximum (was 32).
- Both tool files read the API key from `.env` (`ONLINECOMP`) via `python-dotenv`.

### Dependencies
- Installed into `.venv`: `mlflow`, `langchain-openai`,
  `langgraph-checkpoint-sqlite`, `ipykernel` (`python-dotenv` was already present).

## [0.1.0] - initial commit
- Basic code execution function (`tool_judge.py`) and test case generator
  (`tool_testcase.py`), plus `main.ipynb`.
