# Changelog

All notable changes to this project. Newest first.

## [Unreleased]

### Added
- `subgraph.py`: `language` is now a state field. `parse` detects the language of
  the code (C, C++, Java, JavaScript, Python, Go or Rust) and every node uses it:
  the test-case, diagnosis, verification and repair prompts name the language and
  the `language_id` for `execute_code`, and the repair prompt no longer says
  "same language of the original code". Fixes the repair step returning Python
  for C++ input.
- `subgraph.py`: MLflow setup is wrapped in `try`, so the module imports when the
  MLflow server is down (tracing is disabled, with a message).
- `web/`: local web app. `web/backend/app.py` (FastAPI) runs the graph and streams
  each node's changed fields as NDJSON on `POST /api/run`. `web/frontend/index.html`
  is a single page: raw input box, Enter button, one box per update, then the
  corrected code and the final state. API keys stay in the backend.
  Run from the project root: `python -m uvicorn web.backend.app:app --host 127.0.0.1 --port 8000`.
- `subgraph.py`: the code from `main copy.py` refactored into three subgraphs
  (diagnosis, test-case generation, repair and verify), joined by a parent graph.
  `main copy.py` is unchanged.
- `subgraph.py`: the test-case subgraph skips its work on a diagnosis retry, so
  re-running it to satisfy the join costs no extra model calls.
### Fixed
- `subgraph.py`: `InvalidUpdateError` on `problem_statement`. The diagnosis and
  test-case subgraphs now declare `output_schema` (`DiagnosisOutput`,
  `TestCaseOutput`), so they write back only the keys they own.
- `subgraph.py`: `verify_edge` returned `"diagnose"`, which is not a parent node;
  it now retries `diagnosis_phase` and `tc_phase`.
- `subgraph.py`: `verify_diagnosis` joins both parallel phases with a list edge, so
  it no longer runs when only the faster branch finishes.
- `subgraph.py`: diagnosis feedback is added on every retry, because each subgraph run starts with empty messages.
- `subgraph.py`: the prompt named `run_knapsack_test`, which does not exist; it now names `execute_code`.
- `subgraph.py`: `tc_parser` writes to `generated_test_cases` (the `test_cases` key in `main copy.py` is not a state field).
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
