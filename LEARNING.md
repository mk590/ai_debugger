# Learning log

Lessons from building this project with Claude. Newest first.

## 2026-12-08: Turning functions into agent tools

**My understanding:** "import langchain in both tool files and make my
functions tools."

**Correct, with three refinements:**
1. You only need `langchain_core`, not the full `langchain` package:
   `from langchain_core.tools import tool`.
2. Don't decorate the original function if it has arguments the model
   shouldn't control. `code_execute` takes `api_key` and `base_url`, and
   `@tool` would show those to the LLM as arguments it can fill in. Instead,
   write a small wrapper tool with only the arguments the model should set,
   and call the original function inside it.
3. Tool arguments must be JSON-serializable. The LLM only sends text,
   numbers, lists and dicts, so it can't pass a Python function like
   `generator_fn`. The fix is to take the generator as **code text**, run it
   in the sandbox, and adapt the result back into `generator_fn`.

**How the model sees a tool:** the function name becomes the tool name, the
docstring becomes the description, and the type hints become the argument
schema. With `@tool(parse_docstring=True)`, the Google-style `Args:` section
supplies a description for each argument. Without it, the model sees only
argument names. Good docstrings are effectively prompt engineering.

**Safety:** never `exec()` code the LLM wrote on your own machine. Send it
to the sandbox.

**Next step:** a tool is only visible once you bind it:
`llm.bind_tools([execute_code, generate_testcases])`, and add the same list
to `ToolNode` in the graph.

## 2026-12-08: MLflow tracking URI and WSL

- `mlflow.set_tracking_uri(uri)` sets where runs and traces are stored. If
  you don't set it, MLflow 3.x uses a local SQLite file (`mlflow.db`) in the
  working directory.
- In WSL2 **NAT** mode, `127.0.0.1` inside WSL is WSL itself, not Windows.
  An MLflow server running on Windows can't be reached that way.
- Fixes: run MLflow inside WSL; **or** set `networkingMode=mirrored` in
  `C:\Users\<you>\.wslconfig` and run `wsl --shutdown`; **or** start MLflow on
  Windows with `--host 0.0.0.0`, allow the port through the firewall, and use
  the Windows host IP (the WSL default gateway, `ip route show default`).

## 2026-12-08: Secrets and API calls

- Keep keys in `.env` (git-ignored) and load them with `python-dotenv`:
  `load_dotenv()` then `os.getenv("ONLINECOMP")`.
- Read the provider's docs before trusting example code. onlinecompiler.io
  serves its Judge0-compatible API under `/api/judge0`, and batches are capped
  at 20, not 32.
