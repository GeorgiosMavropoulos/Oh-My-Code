# Oh-My-Code 🧑‍💻

```text
 ██████╗ ██╗  ██╗    ███╗   ███╗██╗   ██╗     ██████╗ ██████╗ ██████╗ ███████╗
██╔═══██╗██║  ██║    ████╗ ████║╚██╗ ██╔╝    ██╔════╝██╔═══██╗██╔══██╗██╔════╝
██║   ██║███████║    ██╔████╔██║ ╚████╔╝     ██║     ██║   ██║██║  ██║█████╗
██║   ██║██╔══██║    ██║╚██╔╝██║  ╚██╔╝      ██║     ██║   ██║██║  ██║██╔══╝
╚██████╔╝██║  ██║    ██║ ╚═╝ ██║   ██║       ╚██████╗╚██████╔╝██████╔╝███████╗
 ╚═════╝ ╚═╝  ╚═╝    ╚═╝     ╚═╝   ╚═╝        ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝

                  . - ~ ~ ~ - .
              . '  ( )  ( )  ( ) ' .
            /  ( )   ~  ~  ~   ( )  \

           |  ( )  . - - - - .  ( )  |
           |  ( ) /           \ ( )  |
            \  ~ |   __   __   | ~  /

             |   |  (o ) (o )  |   |
             |   |      ^      |   |
              \  |   .-----.   |  /
               \ |  /       \  | /
                \| |  ~===~  | |/

                 |  \       /  |
                  \  '-----'  /
               _.-'\  '---'  /'-._
             .'     '-.___.-'     '.
            /   BACHMANITY INSANITY  \
```

### Your AI-powered multi-agent companion for code generation, documentation, testing, and retrieval.

Oh-My-Code takes a software task in plain language, for example
*"write a Pacman game trained with Q-learning"*, and turns it into working code. The model
does not just print code: it calls tools that create and edit files on disk, runs the result
inside a hardened Docker sandbox, and fixes errors using the execution output. Separate
agents can then document the code and write unit tests for it.

The app is **model-agnostic**: it uses LangChain's `init_chat_model` with a
`provider:model` specification, so you can run it with Google Gemini, DeepSeek, or any
other LangChain provider package you install. It combines LangGraph orchestration,
streaming agent loops, a tool-routing orchestrator, conversational memory, sandboxed
execution, checklists, and chain-of-thought visibility in the terminal.

---

## ✨ What it does

- **Orchestrator agent** — routes each chat request to the coding, testing, web search,
  or documentation agent via tool calls, carries the shared workspace state between them,
  and can answer simple non-coding questions directly without calling any specialist.
- **Coding agent** — writes code in the language you request (or Python by default),
  inspects the workspace, creates/edits files, runs the code in Docker, and iteratively
  fixes errors.
- **Test writer agent** — reads generated source files, writes unit tests, runs them in the
  sandbox, reports covered test cases, and can apply targeted fixes to genuine source bugs.
- **Documentation writer agent** — reads generated code and writes concise documentation
  (available as workflow option `4`).
- **Interactive CLI** (`inference/entry_point.py`) — starts with the ASCII banner, guides
  first-run API key/model setup, keeps a continuous chat loop per session, prints the
  orchestrator's final answer, and renders checklists.
- **Model-agnostic LLM client** (`backend/llm/llm_client.py`) — validates inputs and
  initializes any installed LangChain provider from `provider:model`.
- **Provider-agnostic error mapping** (`backend/api_errors/error_mapping.py`) — turns
  provider API/transport exceptions into a standard `[code STATUS] retryable=... cause=...
  action=...` message across Gemini, DeepSeek, OpenAI, Anthropic, and others.
- **Tool-using agents** — file creation/reading/editing, directory listing, checklist
  tracking, chain-of-thought printing, agent delegation, Docker execution, and git commands.
- **Git execution** — coding and testing agents can inspect branches/status, create and
  delete `feature/<name>` branches, stage files with `git_add`, commit, and push to a
  remote the user configured.
  Every command is validated, runs without a shell in the shared workspace, and is gated
  behind prompt guardrails (only when the user asked, exact user-supplied names, stop on
  failure).
- **Hardened code execution** — network-isolated, read-only, resource-limited Docker
  containers for Python, JavaScript, TypeScript, shell, Go, Rust, and Java.
- **Workspace safety** — all file operations are confined to the folder the CLI was
  started in (the current working directory), path traversal and absolute paths escaping
  that folder are blocked, and existing user folders are never deleted.
- **Conversational memory** — LangGraph `InMemorySaver` checkpoints keyed by a per-session
  thread ID, with `messages` carried through the graph state across turns.
- **Web search module** (`backend/tools/search/web_search.py`) — DuckDuckGo HTML search,
  concurrent `httpx` page fetching, and `trafilatura` text extraction, packaged as a
  LangChain tool and exposed through the web search agent.
- **Document ingestion & retrieval modules** — PDF/DOCX/TXT/MD loaders, recursive text
  splitting, Gemini embeddings, and ChromaDB storage/search are available under
  `backend/ingestion/` and `backend/retrieval/`, plus the `RagTool` wrapper
  (`backend/tools/rag/rag.py`) with in-memory embedding storage and cosine-similarity
  retrieval (not yet wired into the CLI workflow).

---

## 🧠 Architecture & workflow

### 1. Inference entry point (`inference/entry_point.py`)

The async CLI entry point manages the user session:

- Prints the ASCII banner (`inference/banner.py`).
- Loads `.env` and checks that both an API key and `MODEL` are configured. If not, it runs
  the setup flow and persists values to `.env`.
- Shows a three-option menu:
  1. Chat with Oh My Code Agent
  2. Setup API keys and model
  3. Exit
- For chat, generates a UUID `thread_id` per chat session, initializes the graph state on
  the first turn, and streams graph updates with `graph.astream(..., stream_mode="values")`.
- Prints the formatted error if one was returned, then prints the orchestrator's final
  message under `Oh My Code:`.
- Renders the coding checklist and testing checklist separately, labelled by the agent
  that produced them.
- Keeps asking for follow-up requests until the user types `back` to return to the menu
  (`exit`, `quit`, `back`, `/back` are accepted exit-chat commands).

### 2. Workflow orchestration (`workflow/workflow.py`)

`Workflow` builds and compiles LangGraph `StateGraph` graphs with `InMemorySaver`. By
default its workspace is the current working directory — the folder the user started the
CLI in — and every agent writes files there (never into a fixed `generated/` folder and
never outside the start folder). The `execute_workflow(agent_name)` options are:

- **Option 1** — Coding agent (`generate_code`)
- **Option 2** — Tester / Test Writer (`write_tests`)
- **Option 3** — Web Search agent (`search_web`)
- **Option 4** — Documentation Writer (`write_documentation`)
- **Option 5** — Orchestrator node (`orchestrate`), which routes requests to the specialist
  agents at runtime. The CLI currently selects this option for chat.

### 3. Agents (`backend/agents/`)

- **`CodingAgent`** — async tool-calling loop (up to 20 iterations) using streaming LLM
  responses. Binds file tools, `run_code`, the seven git tools, checklist tools, and
  `tool_thought`. Tracks created files in `generated_files` and formats errors via
  `LLMErrors`. Also exposes `execute_git_commands(...)`, a standalone async method that
  runs a git action outside the generation loop (see Git execution tool below).
- **`TestWriter`** — async tool-calling loop for authoring tests. Receives
  `generated_files` from state, reads source files, writes tests, optionally runs them in
  Docker, can patch confirmed source bugs with `edit_file`, and binds the same seven git
  tools plus its own `execute_git_commands(...)`. Its progress steps live in its own
  `test_checklist`, so it never overwrites the coding agent's `checklist`.
- Both agents create their `GitExecutionTool` lazily: if the workspace is not an
  initialized git repository, the git tools are omitted from the tool list and
  `execute_git_commands` returns a clear `git init` error instead of crashing.
- **`DocumentationWriter`** — invokes the LLM with the generated code and returns concise
  documentation in `docs`.
- **`OrchestratorAgent`** — LangGraph node for option `5`. It holds a `CodingAgent`, a
  `TestWriter`, a `SearchAgent`, and a `DocumentationWriter`, exposing them as the routing
  tools `call_coding_agent`, `call_testing_agent`, `call_web_search_agent`, and
  `call_documentation_agent` (via `CallAgentTools`), plus `tool_thought`. It streams responses
  for up to 10 iterations, executes tool calls, extracts the specialist result summary,
  copies `checklist`, `test_checklist`, `generated_files`, `code`, and `docs` back into the
  graph state, and returns the final plain-text answer. It answers simple non-coding
  questions directly without tool calls. Delegated state is tracked per async task via a
  `ContextVar`.

### 4. Graph state (`backend/state/state.py`)

`State` is a `TypedDict` with:

- `task` — the user request
- `code` — generated code or final summary
- `docs` — generated documentation
- `checklist` — list of `{"step": str, "done": bool}` items owned by the coding agent
- `test_checklist` — list of `{"step": str, "done": bool}` items owned by the test writer
- `generated_files` — list of files created by the agents (used by the test writer)
- `messages` — LangGraph message list with `add_messages`
- `error` — formatted error message, if any

### 5. LLM client (`backend/llm/llm_client.py`)

- Reads an API key from `API_KEY` (falling back to legacy `GEMINI_API_KEY`) and the model
  specification from `MODEL`.
- Accepts `provider:model`, for example `google_genai:gemini-2.5-flash`,
  `deepseek:deepseek-chat`, `openai:gpt-4o`, or `anthropic:claude-3-5-sonnet-latest`.
  Bare `gemini*` models default to the `google_genai` provider; other bare names rely on
  LangChain provider inference.
- Validates model name (no whitespace, valid `provider:model` shape), temperature
  (finite, non-negative int/float, not bool), and API key (non-empty string).
- Calls `init_chat_model(..., timeout=60, max_retries=2)` and raises an actionable
  `ImportError` when the matching LangChain provider package is missing.
- Agents instantiate it with `temperature=0.5`.

### 6. Error mapping (`backend/api_errors/error_mapping.py`)

`LLMErrors.format_error(exc)` resolves exceptions against `LLM_ERROR_MAP` and
`STATUS_ALIASES`:

- Handles `TimeoutError`/timeout-named and `ConnectionError` exceptions directly.
- Extracts an HTTP status code from `exc.code`, `exc.status_code`, `exc.response`, or a
  4xx/5xx number in the message.
- Normalizes provider-specific status strings (e.g. `invalid_api_key`,
  `resource_exhausted`, `overloaded_error`) into canonical statuses such as
  `UNAUTHORIZED`, `RATE_LIMIT`, `OVERLOADED`.
- Returns a readable string with the status, `retryable` flag, cause, and action, or
  `[UNEXPECTED_ERROR]` for unmapped exceptions.

### 7. Prompts (`backend/prompts/`)

- `orchestrator_prompt/orchestrator_prompt.py` — instructs the orchestrator to route
  requests to tool 1 (`call_coding_agent`), tool 2 (`call_testing_agent`), tool 3
  (`call_web_search_agent`), or tool 4 (`call_documentation_agent`), answer simple
  questions directly without tools, keep a short `tool_thought` before each routing call,
  and stop after summarizing the specialist result.
- `code_prompt/code_prompt.py` — instructs the coding agent to call `tool_thought` before
  every action, inspect the workspace with `run_ls`/`read_file`, plan with `add_step`, put
  each class in its own file, create files with `create_code_file`, verify with `run_code`,
  fix failures with `edit_file` (up to 3 attempts per issue), and finish with a summary.
  It includes a `## Git Commands` section listing all seven git tools, including
  `git_add(filepaths)` for staging (`git add -- <filepaths>`), and their guardrails.
- `test_code_prompt/tester_prompt.py` — instructs the test writer to read source files,
  create one test file per class, run tests in the sandbox, diagnose failures, fix tests
  (or confirmed source bugs) with `edit_file`, and report coverage with
  `display_covered_testing`. It carries the same `## Git Commands` guardrails.
- Git guardrails in both prompts: git tools (including `git_add`) are forbidden unless the user explicitly
  asked for a git action; the agent must use exactly the remote name/URL and branch name
  the user gave; it must never claim a branch/commit/push happened unless the tool
  returned `exit code 0`; it must ask the user for missing branch/repo/commit-message
  values instead of guessing or defaulting to `origin`/`main`; and it must stop
  immediately on any git failure without implying success.
- Coding and testing prompts enforce live `tool_thought` output and a 20-tool-call limit;
  the orchestrator prompt asks for at most 10 tool calls.

---

## 🛠️ Tools & hardened sandbox

### File tools — `CodeTool` (`backend/tools/code/create_code_file.py`)

All paths are resolved inside the workspace (the current working directory by default,
i.e. the folder the CLI was started in); `..` and absolute paths escaping the workspace
are rejected.

| Tool | Purpose |
|---|---|
| `create_code_file(filename, code)` | Create or overwrite a file with complete source code |
| `read_file(filename)` | Read a workspace file |
| `edit_file(filename, old_code, new_code)` | Replace a unique snippet in an existing file |
| `run_ls(directory_path=".")` | List files and directories inside the workspace |
| `display_covered_testing(test_cases)` | Format covered test cases as a numbered list |

### Execution tool — `CodeExecutionTool` (`backend/tools/code/execute_code.py`)

Detects the runtime from the file extension and runs the file in an ephemeral Docker
container with a 30-second timeout:

| Extension | Image | Command |
|---|---|---|
| `.py` | `python:3.13-slim` | `python <file>` |
| `.js` | `node:22-slim` | `node <file>` |
| `.ts` | `node:22-slim` | `node --experimental-strip-types <file>` |
| `.sh` | `alpine:3.21` | `sh <file>` |
| `.go` | `golang:1.24-alpine` | `go run <file>` |
| `.rs` | `rust:1.85-slim` | `rustc <file> -o /tmp/app && /tmp/app` |
| `.java` | `eclipse-temurin:21-jdk-alpine` | `java <file>` |

Sandbox hardening: `--rm`, `--init`, `--network none`, `--memory 512m`, `--cpus 1`,
`--pids-limit 128`, `--read-only`, writable `tmpfs` at `/tmp` (128 MB),
`--cap-drop ALL`, `--security-opt no-new-privileges`, and unprivileged user `65534:65534`.
The workspace is mounted read-only at `/app`; output is truncated to the last 4,000
characters. Go, Rust, and Java runs also get `HOME=/tmp` and `GOCACHE=/tmp/go-cache`.

### Git execution tool — `GitExecutionTool` (`backend/tools/git/git_commands_execution_tool.py`)

Runs a small, restricted set of git commands inside a fixed working directory using
argument lists (no shell). All user-supplied values are validated before git is invoked,
and every method returns `exit code <n>` followed by combined stdout/stderr (or an
`Error: ...` message).

| Tool / method | Git command |
|---|---|
| `view_git_branch()` | `git branch` |
| `view_git_status()` | `git status` |
| `change_branch(branch_name)` | `git checkout -b feature/<branch_name>` (a `feature/` prefix already present is kept) |
|| `delete_branch(branch_name)` | `git branch -d feature/<branch_name>` |
|| `git_add(filepaths)` | `git add -- <filepaths>` (single path, list of paths, or `.` to stage all) |
|| `execute_commit(commit_message)` | `git commit -m "<commit_message>"` |
| `push_changes(repository, branch)` | `git push <repository> <branch>` |

Validation and safety:

- Constructor checks: `workdir` defaults to the current directory and must exist and be
  a directory; `timeout_seconds` (default 30) must be a positive integer; the directory
  must be inside an initialized git repository, otherwise
  `GitRepositoryNotInitializedError` (a `ValueError` subclass) is raised.
- `_validate_branch_name` rejects empty names, leading `-`, spaces, `..`, trailing `/`,
  and `.lock` suffixes; `_validate_remote` rejects URLs and option-like values.
- `git_add` normalizes a single string or list of paths, rejects empty lists, blank or
  non-string entries, option-like values starting with `-`, and absolute paths or `..`
  entries escaping the repository; `git` is invoked with `--` before the paths.
- `push_changes` only pushes to a remote name the user already configured
  (`git remote`), and reports the available remotes when the requested one is unknown.
- All commands run through `_run_git` with a timeout; a missing git binary or a timeout
  is returned as an error string.
- `as_tools()` exposes all seven methods as LangChain `StructuredTool` objects.

### Agent git capability — `execute_git_commands`

`CodingAgent` and `TestWriter` both expose an async method that runs a git action
**outside** the code/test generation loop (no LLM call is made), so it can be invoked
after generation finishes or from a workflow node:

```python
await agent.execute_git_commands(
    branch_name=None,      # required for checkout / delete / push
    repository=None,       # remote name for push (defaults to "origin", must be configured)
    workdir=None,          # optional other repository directory
    git_action=None,       # branch | status | checkout | delete | commit | push
    commit_message=None,   # required for commit
)
```

- Action aliases are accepted (`view_git_branch`, `view_git_status`, `change_branch`,
  `delete_branch`, `execute_commit`, `push_changes`). `git_add` is exposed to the agents
  as a bound tool but is not an `execute_git_commands` action.
- A validator returns explicit error strings when a required parameter is missing
  (`branch_name` for checkout/delete/push, `commit_message` for commit) or when the
  action is unsupported, before any git command runs.
- Behavior and error handling are covered by the unit tests listed below.

### Orchestrator routing tools — `CallAgentTools` (`backend/tools/agent/call_agent_tools.py`)

| Tool | Purpose |
|---|---|
| `call_coding_agent(task)` | Delegate a code creation/edit/fix task to the coding agent |
| `call_testing_agent(task)` | Delegate a test-writing task to the testing agent |
| `call_web_search_agent(task)` | Delegate a web search/research task to the web search agent |
| `call_documentation_agent(task)` | Delegate a documentation task to the documentation writer |

The delegation callbacks live in `OrchestratorAgent`; `CallAgentTools` only wraps them as
LangChain `StructuredTool` instances.

### Web search — `WebSearchTool` (`backend/tools/search/web_search.py`)

`WebSearchTool` queries DuckDuckGo's HTML endpoint, extracts result URLs, downloads pages
concurrently with `httpx`, and strips boilerplate with `trafilatura`. It validates
constructor options (`default_max_results` 1–20, `default_max_chars` >= 100, positive
`timeout`) and search inputs (non-empty query up to 500 chars). The LangChain tool is
exposed as `custom_web_search(query)` and returns top results with titles, URLs, and
cleaned text (falling back to the search snippet when a page cannot be scraped). It is
used by `SearchAgent` (workflow option `3`) and exposed to the orchestrator through
`call_web_search_agent`.

### Document RAG tool — `RagTool` (`backend/tools/rag/rag.py`)

`RagTool` wraps the ingestion pipeline (loaders, text splitter, Gemini embeddings) in
one class with two public methods:

| Method | Purpose |
|---|---|
| `store_document(document_path)` | Load a `.pdf`/`.docx`/`.txt`/`.md` file, split it into chunks, embed them, and store them in memory (re-storing the same path replaces its old chunks) |
| `retrieve(query, top_k=3)` | Embed the query, rank stored chunks by cosine similarity, and return the top `top_k` chunks joined by `\n\n---\n\n` |

Validation covers constructor arguments (`chunk_size`, `chunk_overlap`, `batch_size`
1–100), path type/existence/extension, blank documents, empty split results, embedding
API error strings, malformed or mismatched embedding vectors, empty-store retrieval,
non-integer or non-positive `top_k`, and vector dimension mismatches.

```python
rag = RagTool(chunk_size=1000, chunk_overlap=200)
rag.store_document("docs/notes.md")
context = rag.retrieve("How does the splitter work?", top_k=3)
```

The store is in-process (a list of embedded chunks, no ChromaDB), so it is lightweight
and not yet bound to any agent or workflow node.

### Coordination tools

- **`ChecklistTool`** (`backend/tools/agent/checklist_tools.py`) — `add_step`,
  `complete_step`, and `format_checklist` for user-visible progress tracking.
- **`ThoughtTool`** (`backend/tools/agent/tool_thought.py`) — `tool_thought` prints the agent's
  reasoning to the terminal (`THOUGHT: ...`) before each action.

### Workspace cleanup — `backend/clean_old_files/clean_old_files_ttl.py`

`cleanup_old_workspaces` deletes directories under a given base dir older than the TTL.
It is no longer invoked by the workflow: the workspace is now the user's own folder, so
automatic deletion on startup could destroy the user's project directories.

---

## 📚 Ingestion & retrieval modules

These modules exist and are unit-tested, but are not connected to the CLI agents yet:

- **`backend/ingestion/loaders.py`** — loads `.pdf`, `.docx`, `.md`, and `.txt` files.
- **`backend/ingestion/text_splitter.py`** — wraps `RecursiveCharacterTextSplitter`
  (default chunk size 1000, overlap 200).
- **`backend/ingestion/embeddings.py`** — batches text through Gemini embeddings
  (`gemini-embedding-2`).
- **`backend/retrieval/vector_store.py`** — ChromaDB persistent collection; stores chunks
  with deterministic SHA-256 IDs and supports semantic search.
- **`backend/tools/rag/rag.py`** — `RagTool`, a simple in-memory RAG wrapper around the
  three ingestion modules above: `store_document()` loads, splits and embeds a document,
  and `retrieve()` returns the chunks most similar to a query by cosine similarity.

---

## 📁 Project structure

```text
Oh-My-Code/
├── inference/
│   ├── banner.py                    # ASCII banner (title + Erlich Bachman)
│   └── entry_point.py               # async interactive CLI entry point
├── workflow/
│   └── workflow.py                  # LangGraph workflow orchestration
├── backend/
│   ├── agents/
│   │   ├── coding_agent.py          # code generation with tool calling
│   │   ├── documentation_write.py   # documentation writing agent
│   │   ├── orchestrator_agent.py    # routing orchestrator (coding/testing/web search/documentation delegation)
│   │   ├── search_agent.py          # web search agent
│   │   └── test_writer.py           # unit test writing agent
│   ├── api_errors/
│   │   └── error_mapping.py         # provider-agnostic error map & formatting (LLMErrors)
│   ├── clean_old_files/
│   │   └── clean_old_files_ttl.py   # stale workspace cleanup
│   ├── ingestion/                   # loaders, text splitter, embeddings
│   ├── llm/
│   │   └── llm_client.py            # provider-agnostic LangChain LLM client
│   ├── prompts/
│   │   ├── code_prompt/             # coding agent system prompt
│   │   ├── orchestrator_prompt/     # orchestrator routing system prompt
│   │   └── test_code_prompt/        # test writer system prompt
│   ├── retrieval/
│   │   └── vector_store.py          # ChromaDB vector storage and search
│   ├── state/
│   │   └── state.py                 # shared LangGraph state TypedDict
│   ├── tests/                       # pytest suite (17 test modules), grouped by area
│   │   ├── agents/                  # coding, search, documentation, test-writer, orchestrator tests
│   │   ├── core/                    # CLI entry point and shared state tests
│   │   ├── ingestion/               # loaders, splitter, embeddings tests
│   │   ├── llm/                     # LLM client, providers, error mapping tests
│   │   ├── prompts/                 # system prompt tests
│   │   ├── retrieval/               # vector store tests
│   │   └── tools/                   # mirror of backend/tools/ (agent, code, git, rag, search)
│   └── tools/
│       ├── agent/
│       │   ├── call_agent_tools.py  # orchestrator delegation tools
│       │   ├── checklist_tools.py   # checklist tools
│       │   └── tool_thought.py      # chain-of-thought terminal output tool
│       ├── code/
│       │   ├── create_code_file.py  # file tools (CodeTool)
│       │   └── execute_code.py      # Docker sandbox execution tool
│       ├── git/
│       │   └── git_commands_execution_tool.py  # git execution tool (GitExecutionTool)
│       ├── rag/
│       │   └── rag.py               # RagTool: embed documents and retrieve chunks
│       └── search/
│           └── web_search.py        # DuckDuckGo + trafilatura web search tool
├── src/
│   ├── devbuddy/                    # package source
│   └── *.cpp                        # C++ provider sketches
├── generated/                       # legacy default workspace (no longer used; agents write to cwd)
├── pyproject.toml                   # project metadata & dependencies (uv)
├── requirements.txt                 # pinned dependencies
└── README.md
```

---

## 🛠️ Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.13 (`requires-python = ">=3.12,<3.14"`) |
| Agent orchestration | LangGraph (`StateGraph`, `InMemorySaver`, async streaming) |
| LLM framework | LangChain (`init_chat_model`, tool calling) |
| Models | Provider-agnostic: Google Gemini, DeepSeek, OpenAI, Anthropic, etc. |
| Vector database | ChromaDB |
| Embeddings | Google Gemini embeddings (`google-genai`) |
| Web search | DuckDuckGo HTML, `httpx`, BeautifulSoup, `trafilatura` |
| Sandboxed execution | Docker (ephemeral, network-isolated, read-only containers) |
| Testing | pytest |
| Packaging | uv / `pyproject.toml` |

---

## 🚀 Getting started

### Requirements

- Python 3.12 or 3.13
- Docker (for sandboxed code execution)
- An API key for your chosen LLM provider
- The matching LangChain provider package (`langchain-google-genai` and
  `langchain-deepseek` are included; install others such as `langchain-openai` or
  `langchain-anthropic` if you use those providers)

### Install

```bash
git clone https://github.com/GeorgiosMavropoulos/Oh-My-Code
cd Oh-My-Code
```

With uv (recommended; `pyproject.toml` is the source of truth):

```bash
uv sync
```

Or with pip and the pinned requirements file:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configure

Create a `.env` file in the project root (or let option 2 in the CLI create it for you):

```env
API_KEY=your_provider_api_key
MODEL=google_genai:gemini-2.5-flash
```

Examples of `MODEL` values:

```env
MODEL=google_genai:gemini-2.5-flash
MODEL=deepseek:deepseek-chat
MODEL=openai:gpt-4o
MODEL=anthropic:claude-3-5-sonnet-latest
```

Bare Gemini model names (for example `MODEL=gemini-2.5-flash`) are treated as
`google_genai`. The legacy `GEMINI_API_KEY` variable is still accepted when `API_KEY` is
not set. Setup option 2 in the CLI prompts for a key and model and saves them to `.env`;
enter `back` at either prompt to keep the existing configuration.

### Run

```bash
python -m inference.entry_point
```

or with uv:

```bash
uv run python -m inference.entry_point
```

Inside the CLI, choose **1** to chat with the orchestrator, **2** to change the API
key/model, or **3** to exit. During chat, type `back` to return to the main menu. Agents
print live chain-of-thought lines (`THOUGHT: ...`), and the CLI prints the final answer
plus the coding and testing checklists.

---

## 🆕 Recent changes

### RAG tool (`backend/tools/rag/rag.py`)

- Added `RagTool` with two public methods — `store_document(document_path)` and
  `retrieve(query, top_k=3)` — built on the existing `Loaders`, `TextSplitter` and
  `Embeddings` classes.
- Documents are stored as embedded chunks in memory and ranked with pure-Python cosine
  similarity (no ChromaDB dependency); re-storing the same path replaces its old chunks.
- Extensive validation with `TypeError`/`ValueError`/`FileNotFoundError`/`RuntimeError`
  for inputs, files, embedding API failures and vector shape/dimension problems.
- Module docstring, class/method docstrings and inline comments throughout.

### Tools organized into subpackages

`backend/tools/` flat files were moved into domain folders (with `__init__.py`):

| Folder | Modules |
|---|---|
| `agent/` | `call_agent_tools.py`, `checklist_tools.py`, `tool_thought.py` |
| `code/` | `create_code_file.py`, `execute_code.py` |
| `git/` | `git_commands_execution_tool.py` |
| `rag/` | `rag.py` |
| `search/` | `web_search.py` |

All imports in `backend/agents/` (`coding_agent.py`, `orchestrator_agent.py`,
`search_agent.py`, `test_writer.py`) and `inference/entry_point.py` were updated to the
new module paths (for example `backend.tools.code.execute_code`).

### Tests organized into folders

`backend/tests/` now groups test modules by area, mirroring the tools layout:

- `agents/` — `test_agents.py`, `test_search_agent.py`
- `core/` — `test_entry_point.py`, `test_state.py`
- `ingestion/` — `test_embeddings.py`, `test_loaders.py`, `test_splitter.py`
- `llm/` — `test_llm_client.py`, `test_llm_errors.py`, `test_llm_providers.py`
- `prompts/` — `test_prompts.py`
- `retrieval/` — `test_vector.py`
- `tools/agent/test_tool_thought.py`
- `tools/code/test_tools.py`
- `tools/git/test_git_commands_execution_tool.py`
- `tools/rag/test_rag_tools.py`
- `tools/search/test_web_search_tool.py`

Import paths and `@patch` targets were updated, the `sys.path` bootstrap in
`test_embeddings.py`/`test_vector.py` now points two levels up to `backend/`, and new
`__init__.py` files were added to every package folder.

### New tests

- `backend/tests/tools/rag/test_rag_tools.py` — 53 tests covering `store_document` and
  `retrieve` (real loaders/splitter on temp files, mocked Gemini embeddings): happy
  paths, re-store replacement, multi-source storage, every invalid input, missing or
  unsupported files, blank documents, loader/splitter errors, embedding error strings,
  malformed vectors, similarity ordering, `top_k` handling, and empty-store retrieval.

### Docs

- This README now reflects the new tool/test layout, documents `RagTool`, and lists these
  changes.

---

## 🧪 Tests

The test suite lives in `backend/tests/` and covers:

| Test File | Covers |
|---|---|
| `agents/test_agents.py` | Coding, documentation, test-writing agents, and orchestrator routing/context passing |
| `ingestion/test_embeddings.py` | Embedding initialization, batching, and API error handling |
| `core/test_entry_point.py` | CLI menu, chat loop, setup flow, config checks, and exit handling |
| `tools/git/test_git_commands_execution_tool.py` | `GitExecutionTool` constructor validation, not-initialized-repository exception, all git actions including `git_add` (single/multiple paths, `.`, invalid/out-of-repo paths, staged-result checks), the seven-tool `as_tools()` names, and agent `execute_git_commands` integration for coding and testing agents |
| `llm/test_llm_client.py` | LLM client argument validation and `provider:model` parsing |
| `llm/test_llm_errors.py` | Provider-agnostic error mapping and readable formatting |
| `llm/test_llm_providers.py` | `provider:model` forwarding, provider switching, and missing-package errors |
| `ingestion/test_loaders.py` | File validation and PDF/DOCX/text/markdown loading |
| `prompts/test_prompts.py` | Coding, testing, and orchestrator system prompts, including the `## Git Commands` sections, `git_add` in the tool lists, and guardrails |
| `agents/test_search_agent.py` | Web search agent loop, tool calls, errors, and state handling |
| `ingestion/test_splitter.py` | Chunk validation and recursive splitting |
| `core/test_state.py` | Shared LangGraph state structure |
| `tools/agent/test_tool_thought.py` | Chain-of-thought terminal output tool |
| `tools/code/test_tools.py` | File safety, path traversal, Docker flags, language runtimes, and `CallAgentTools` |
| `retrieval/test_vector.py` | ChromaDB initialization and validation, chunk IDs, store/retrieve |
| `tools/rag/test_rag_tools.py` | `RagTool` document storage and retrieval: chunking, embedding, similarity ranking, and input validation |
| `tools/search/test_web_search_tool.py` | Web search validation, HTML result parsing, scraping, and result formatting |

Run them with:

```bash
pytest -v
```

Verified run:

```bash
pytest -q
# 374 passed
```

---

## ⚠️ Current status

- **Workflow options:** `1` = coding agent, `2` = tester, `3` = web search agent,
  `4` = documentation writer, and `5` = orchestrator. The CLI currently uses option `5`
  (orchestrator), which routes to any of the four specialist agents.
- **Full pipeline disabled:** the old chained `generate_code → write_documentation →
  write_tests` branch is no longer wired into `workflow/workflow.py`; use the orchestrator
  (option `5`) to chain agents.
- **RAG not wired in:** ingestion, retrieval and the new `RagTool` exist and pass unit
  tests, but no agent or workflow node currently calls them.
- **Git tools wiring:** the seven git tools (including `git_add`) and
  `execute_git_commands` are wired into the coding and testing agents. Pushing only works
  to remotes the user has already added (`git remote add ...`) and the workspace (or
  explicit `workdir`) must be an initialized git repository; otherwise the git tools are
  not bound and `execute_git_commands` returns an error. `execute_git_commands` supports
  branch, status, checkout, delete, commit, and push only — staging is available through
  the bound `git_add` tool, and the commit action does not stage files automatically.
- **Cleanup bug:** `backend/clean_old_files/clean_old_files_ttl.py` uses `os.path.exists`
  without importing `os`, so a directory it tries to delete raises `NameError`.
- **Stale requirements file:** `requirements.txt` predates the new web-search dependencies
  (`beautifulsoup4`, `trafilatura`) and the added `httpx`/`torch`/`onnxruntime` pinning in
  `pyproject.toml`; prefer `uv sync`.
- **CI Python mismatch:** `.github/workflows/ci.yml` still sets up Python 3.11 while
  `pyproject.toml` requires `>=3.12,<3.14`.
