# ai_debugger: project context

Claude Code loads this file at the start of every session. Keep it current:
it is the running context log for this project.

## Goal
A LangGraph AI agent that debugs code. It runs code in a remote sandbox and
generates verified test cases, using tools.

## Layout
- `tool_judge.py`: `code_execute()` runs one submission. `execute_code` is the agent tool.
- `tool_testcase.py`: `_run_judge0()` (single or batch runner) and
  `generate_verified_testcases()` (generate → validate → solve).
  `generate_testcases` is the agent tool.
- `main.ipynb`: the agent (LangGraph, langchain-openai, SQLite checkpointer, MLflow).
- `graph_image.py`: imported by the notebook but **does not exist yet**.
- `subgraph.py`: the LangGraph agent (parse, diagnosis, test cases, repair subgraphs).
  Its `graph` is imported by the web backend. Run directly with `python subgraph.py`.
- `web/backend/app.py`: FastAPI server that runs the graph. Only the backend reads `.env`.
- `web/frontend/index.html`: minimal page; calls `/api/run` and never sees keys.

## Sandbox API (onlinecompiler.io)
- Judge0-compatible base: `https://api.onlinecompiler.io/api/judge0`
- Auth header `X-Auth-Token: <key>`. The key comes from `.env` as `ONLINECOMP`.
- `POST /submissions?wait=true` (single); `POST /submissions/batch` (max 20);
  `GET /submissions/batch?tokens=a,b` to poll.
- Status id 3 = Accepted; id > 2 = finished. Language ids: 50 C, 54 C++,
  62 Java, 63 JS, 71 Python, 60 Go, 73 Rust.
- Docs: https://onlinecompiler.io/docs, https://onlinecompiler.io/docs/judge0

## Conventions
- **Never commit unless the user explicitly asks.**
- **Change only the code the user asks for.** Put suggestions and planned
  changes in the docs (LEARNING.md / Status below), not in the code.
- Don't change the logic of existing functions when asked only to fix calls.
- Expose functions to the agent through thin `@tool(parse_docstring=True)`
  wrappers. Keep secrets and config (`api_key`, `base_url`) out of tool arguments.
- Never `exec` model-written code locally. Run it in the sandbox.
- After every change, update `CHANGELOG.md`, this file, and `LEARNING.md`
  (for new lessons from the conversation).

## Environment
- Project now lives on Windows at `D:\projects\ai_debugger` (moved from WSL
  `/home/mk/projects/ai_debugger`). Python 3.14 venv at `.venv` (Windows).
  Packages are pinned in `D:\projects\requirements-freeze.txt`.
- MLflow runs on Windows at `http://127.0.0.1:5000`, which the notebook uses.
  Earlier WSL NAT issues no longer apply (see LEARNING.md).

## Design
- `APPROACH.md` holds only the approach the user states in chat. Change it
  only when the user says the approach is changing. Add new entries at the
  top, dated, and never overwrite older entries. No hints or answers in it.
- Current mode: the user writes the code. Claude acts as a teacher and guide:
  no code written and nothing run unless the user asks. Snippets only when asked.

## Status
- [x] Approach written (`APPROACH.md`)
- [x] Code execution function and tool
- [x] Test case generator function and tool
- [x] Agent state as a pydantic model (`DebuggerState`, `TestCase`) in `main.ipynb`
- [ ] (User will do) Rewrite `generate_testcases` to take LLM-written
      `inputs: list[str]` instead of `generator_code` (see LEARNING.md)
- [x] `messages` field (with the `add_messages` reducer) on `DebuggerState`
- [ ] Bind the tools to the agent in `main.ipynb` (`llm.bind_tools([...])`, `ToolNode([...])`)
- [ ] Create `graph_image.py` or remove its import
