# Learning log

Lessons from building this project with Claude. Newest first.

## 2026-12-09: Review of the diagnose / parsedout / edge1 draft

**Python basics**
- Type annotations need Python types (`float`, `str`), not descriptions.
- Two definitions named `diagnose` (a class, then a function) shadow each other.
- `not tool call` is not Python. Use the attribute on the message, not text.
- An `if` block with only a comment is a syntax error. Use `pass` or real code.
- A key typo (`message` vs `messages`) fails at runtime with a `KeyError`.
- `state.confidence` is attribute access and fails on a dict. Dict keys use `["confidence"]`.
- Structured output returns an object, not a dict. Check its type before indexing.

**LLM calls**
- `invoke()` needs the messages. `invoke()` with no argument fails.
- A plain string in a message list becomes a human message. A system prompt must be a `SystemMessage`.
- Tool calls are in the `tool_calls` field of the `AIMessage`, not in its text.
- Claude's `content` can be a list of blocks, not only a string.
- Every tool call needs a matching `ToolMessage`, or the next request is rejected.
- The prompt must name only tools that are actually bound.
- Structured output is a second model call. It adds latency and cost.

**LangGraph**
- An edge function only routes. It returns the name of the next node and does not compute or change state. This is correct.
- An edge should not call a node function. Route to a tool node, which then goes back to `diagnose`.
- A routing edge must return a value. An edge that returns nothing gives the graph no next node.
- Node return dicts use the state field names as strings.
- A loop needs a cap that is checked in the routing edge.
- Graph construction (`StateGraph`, `add_node`, `add_edge`, `add_conditional_edges`, `compile`) must exist before any of this runs.

## 2026-12-09: Tool calling and structured output don't chain on one model

- `bind_tools(...)` and `with_structured_output(...)` can't be chained on the
  same model object. Structured output is implemented as a forced tool call,
  so the two would fight over which schema the model fills in.
- The usual fix is a **two-node pattern**: one node loops on `bind_tools` until
  the model stops calling tools, then a second node makes the structured call.
- Other options exist: putting the final schema in the tool list as a
  pseudo-tool, or passing `response_format` to `bind_tools`. Both depend on
  the provider and add conditions, such as turning off parallel tool calls.
- Structured output still uses the provider's tool-call format underneath, so
  the pairing rules from earlier still apply.
- The pasted note says chaining throws an `AttributeError`. I have not verified
  that error.

## 2026-12-09: Where the "list of messages" input comes from

- Mostly right: a chat model's `invoke` takes a list of messages so the call
  is **model-agnostic**. The same input works for Claude, OpenAI or another
  model.
- It is **not LangGraph's rule.** The shape comes from **LangChain core**
  (`langchain_core`), the layer that defines the chat model interface. LangGraph
  runs your nodes and state, and its message state uses the same message classes.
- Each provider integration (for example `ChatAnthropic` or `ChatOpenAI`) converts
  that list into its own wire format underneath. That is why the provider
  pairing rules still matter, even though your code only sees LangChain messages.
- Passing a plain string or a single prompt is a shortcut LangChain also accepts.
  The list is the general form.

## 2026-12-09: Parallel branches, joins and loops (LangGraph)

- **Fan-out:** several edges out of one node (or two edges from `START`) run
  their targets in the **same super-step**, in parallel. This is how
  `diagnose` and `make_tests` run together.
- **Join:** a node that must wait for several branches needs a **waiting
  edge** (a list of sources to one target). Check this in the graph-api docs
  before you use it. I did not confirm it from the pages I read.
- **Loop pitfall:** if a loop returns to a node that waits for a branch that
  does not run again, the graph can stall. Loop back to the node that does
  the repeated work (`diagnose`), not to the join.
- **Send API:** use it when the number of parallel jobs is only known at
  runtime (for example one job per test case). Not needed for our fixed pair
  of branches.
- **Reducers:** a key written by two parallel nodes needs a reducer.
  Without one, the last write wins. `previous_generated_solutions` needs a
  list-append reducer because each failed fix is added.
- **Recursion limit:** LangGraph stops a run after a number of super-steps and
  raises `GraphRecursionError`. Set it explicitly as a safety net, next to the
  counters in your routing functions.

## 2026-12-09: Provider tool-call pairing (Anthropic and OpenAI)

- **Anthropic:** every `tool_use` block has an id. The `tool_result` must
  reference it with `tool_use_id`. One reply can hold several `tool_use`
  blocks. `disable_parallel_tool_use` limits a turn to one call.
- **OpenAI:** every function call has a `call_id`. The output references it
  with `call_id`. `parallel_tool_calls` turns parallel calls on or off.
- **Same rule for both:** every call must have a matching result in the
  history. Never drop or rebuild `AIMessage`s by hand.
- **Why this matters for us:** `ToolNode` and `add_messages` keep the pairing
  for you, provided the history is not trimmed by hand.
- **Diagnosis should be structured output**, not free text, so the
  confidence and the diagnosis go straight into the pydantic state.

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
