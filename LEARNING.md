# Learning log

Lessons from building this project with Claude. Newest first.

## 2026-12-08: Why wrap functions instead of exposing them (and what big repos do)

**My understanding:** the wrappers are there to stop the endpoints leaking.

**Partly right.** The base URL isn't really a secret. The real reasons are:
1. **The model controls every argument it can see.** If `api_key` or `base_url`
   were tool arguments, the LLM could fill them in wrongly, or a prompt
   injection hidden in the code it reads could make it send your key to an
   attacker's URL. Whatever the model can't see, it can't change.
2. **Tool arguments get logged.** MLflow tracing, LangSmith and the
   checkpointer all record tool inputs, so a key passed as an argument would
   be stored in plain text in your traces and in `checkpoints.sqlite`.
3. **Tokens and accuracy.** Every argument in the schema is sent on each call,
   and fewer, clearer arguments mean fewer wrong tool calls.

**What large repos do** (LangChain integrations, LangGraph templates and similar):
- **Config comes from the environment, not from the model.** Keys live in
  env vars or a secret manager and are read when the client is created.
  LangChain's own integrations store keys as pydantic `SecretStr`, which
  shows as `**********` when printed or logged.
- **Thin tool layer over a client.** One wrapper or client class owns the
  HTTP calls, key, URL, retries and timeouts. The `@tool` function stays small
  and only takes the arguments the model needs. That's the pattern we have
  now (`code_execute` → `execute_code`).
- **Runtime values are injected, not exposed.** For values that are known only
  at run time (user id, session, per-request key), use
  `Annotated[str, InjectedToolArg]` or read them from `RunnableConfig`.
  LangChain removes these from the schema the model sees and fills them in at
  call time.
- **Factory or class tools.** For tools that need setup, use a function
  `make_tools(client)` that returns tools closing over the client, or subclass
  `BaseTool` with the client as a field.
- **Validate and clamp inside the tool.** Check limits (batch ≤ 20, timeouts)
  in the tool itself. Never trust the model to respect them.

## 2026-12-08: Agent state as a pydantic model

- LangGraph accepts a pydantic `BaseModel` as graph state, as well as a
  `TypedDict`. Pydantic adds types, defaults, descriptions and validation
  (`ge` / `le` on counters and confidence).
- Use a nested model (`TestCase` with `stdin` and `expected_output`) instead of
  loose dicts, so every node agrees on the shape. I matched the key names to
  what the tools return.
- Give list fields `Field(default_factory=list)`, never `= []`.
- Don't rely only on `le=5` / `le=10` to stop loops. Check the counters in the
  routing (conditional edge) function and send the graph to `END` when the
  limit is reached.
- For lists that nodes append to (like `previous_generated_solutions`), a
  reducer such as `Annotated[list[str], operator.add]` lets a node return just
  the new item instead of rebuilding the whole list.
- The state now has
  `messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)`.

## 2026-12-08: Why ToolNode needs the `messages` field

`ToolNode` is the bridge between the LLM and your Python functions, and
`messages` is how they talk:
1. It reads the **last `AIMessage`** in `messages` to find which tools the LLM
   asked for (`tool_calls`) and with what arguments.
2. For each call, it takes the unique **`tool_call_id`**, runs the matching
   function, and wraps the output in a **`ToolMessage`** tagged with that same id.
3. It **appends** those `ToolMessage`s back to `messages`.

The ids keep every tool call paired with its result. LLM APIs (OpenAI,
Anthropic) reject the next turn if an assistant tool call has no matching
tool result, or a result has no matching call.

**The `add_messages` reducer** makes nodes *append* to the list instead of
overwriting it, so a node returns only its new messages
(`{"messages": [msg]}`). A message with an existing id replaces the old one.
`tools_condition` reads the same field: if the last `AIMessage` has
`tool_calls`, it routes to `ToolNode`, otherwise to `END`.

## 2026-12-08: Planned change: LLM-written inputs instead of a generator

- **Plan:** drop the random generator. The LLM writes a list of candidate
  inputs, aiming at edge cases, and they go straight to validation, then to
  the brute-force solution to get the expected outputs.
- **Tool shape to write:** `generate_testcases(inputs: list[str],
  validator_code, solution_code, language)`. Inside, pass
  `batch_size=len(inputs)` and `generator_fn=lambda: next(iter_inputs)`, so
  `generate_verified_testcases` keeps working unchanged.
- **Why it's better for debugging:** a model reasoning about the bug can
  target the edge cases most likely to break the code. Random inputs rarely
  hit them.
- **Watch for:** cap at 20 inputs per call (the API batch limit), and keep
  the validator. LLM-written inputs often break the constraints quietly.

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
