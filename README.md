# ai_debugger

A LangGraph agent that debugs competitive-programming code. You give it a problem
with buggy code. It parses the input, finds the bug, checks the diagnosis against
generated test cases, and repairs the code. Every code run happens in a remote
sandbox (onlinecompiler.io, Judge0-compatible API), not on your machine.

A small local web page shows each step as it finishes.

## How it works

```
raw input
   │
   ▼
parse ──────────────┬──────────────────────────────┐
 (problem, code,    │                              │
  tests, language)  ▼                              ▼
              diagnosis_phase                 tc_phase
              (model + execute_code,          (brute-force solution +
               then structured diagnosis)      edge-case tests, each
                    │                          checked in the sandbox)
                    └──────────────┬───────────────┘
                                   ▼
                            verify_diagnosis
                     (retry both phases if rejected, up to 5 times)
                                   ▼
                            repair_phase
                     (repair, verify by running it, retry up to 5 times)
                                   ▼
                          corrected code + final state
```

- **parse** turns the raw text into the problem statement, the buggy code, the
  sample tests and the constraints. It also sets `language` (c, cpp, java,
  javascript, python, go or rust), which every later step uses.
- **diagnosis_phase** and **tc_phase** run in parallel. Each is a subgraph with
  its own message history.
- **verify_diagnosis** checks the diagnosis against the test cases.
- **repair_phase** writes a fix and checks it by running it in the sandbox.

## Project layout

| Path | What it is |
|---|---|
| `subgraph.py` | The agent: state, subgraphs, prompts and the parent graph (`graph`) |
| `tool_judge.py` | `code_execute()` runs one submission in the sandbox; `execute_code` is the agent tool |
| `tool_testcase.py` | Sandbox batch runner, test-case verification, `generate_testcases` tool, and `LANGUAGE_IDS` |
| `web/backend/app.py` | FastAPI server. Runs the graph and streams each update. The only code that reads `.env` |
| `web/frontend/index.html` | Single page: input box, Enter button, one box per update. It never sees keys |
| `learning/` | Working notes and older notebooks from development |

## Setup

The project was tested with Python 3.14. You need a sandbox key for the
onlinecompiler.io Judge0-compatible API, an Anthropic API key, and an MLflow server
for tracing.

1. Create a virtual environment and install the pinned packages from
   `requirements.txt`:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   `requirements.txt` is a `pip freeze` of the project's virtual environment, so
   it also includes packages the app does not import directly.

2. Copy the environment template and fill in your keys:

   ```
   copy .env.example .env
   ```

   | Variable | Used by | Purpose |
   |---|---|---|
   | `ANTHROPIC_API_KEY` | `subgraph.py` (through `init_chat_model`) | Model calls |
   | `ONLINECOMP` | `tool_judge.py` | Sandbox API key (sent as `X-Auth-Token`) |

   `.env` is git-ignored. Do not commit it.

3. Start the MLflow server in a second terminal. The graph sends traces to
   `http://127.0.0.1:5000` and the experiment `ai-code-debugger`:

   ```
   mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
   ```

   If MLflow is not running, the agent still works, but tracing is disabled and
   a message is printed at startup.

## Running

### Web page (recommended)

From the project root:

```
python -m uvicorn web.backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, paste a problem with its buggy code, and press Enter.
Each step appears as a box when it finishes. At the end you see the corrected code
and the final state.

The server listens on `127.0.0.1` only, so it is reachable from this machine only.

### Command line

```
python subgraph.py
```

This runs the sample input at the bottom of `subgraph.py` and prints the final
state. Change `test_raw_input` to try your own problem.

## Notes and limits

- **Runs are slow.** A run makes many model and sandbox calls and can take
  several minutes. Diagnosis retries add more.
- **No authentication.** Anyone who can reach the server can run the agent and
  spend your API credits. Keep it on `127.0.0.1`.
- **Solutions are not proven.** The repair is checked against generated tests,
  which can miss bugs. Read the corrected code before you trust it.
- **Sample tests come from the input.** `parse` reads them from the raw text. If
  they are written as function arguments instead of stdin, the diagnosis sees the
  wrong format.
- **Limits.** Retries stop after 5 diagnosis attempts and 5 repair attempts.
- **Language detection** is done by the model. The sandbox must support the
  detected language (see `LANGUAGE_IDS` in `tool_testcase.py`).

## Status

Working prototype for local use. It has no tests yet.
