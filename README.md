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

Oh-My-Code  takes a software task in plain language, for example
*"write a Pacman game trained with Q-learning"*, and turns it into working code. The model
does not just print code: it calls tools that create and edit files on disk, runs the result
inside a hardened Docker sandbox, and fixes errors using the execution output. Separate
agents can then document the code and write unit tests for it.

The app is **model-agnostic**: it uses LangChain's `init_chat_model` with a
`provider:model` specification, so you can run it with Google Gemini, DeepSeek, or any
other LangChain provider package you install. It combines LangGraph orchestration,
streaming agent loops, conversational memory, sandboxed execution, checklists, and
chain-of-thought visibility in the terminal.

---

## ✨ What it does

- **Coding agent** — writes code in the language you request (or Python by default), inspects
  the workspace, creates/edits files, runs the code in Docker, and iteratively fixes errors.
- **Test writer agent** — reads generated source files, writes unit tests, runs them in the
  sandbox, reports covered test cases, and can apply targeted fixes to genuine source bugs.
- **Documentation writer agent** — reads generated code and writes concise documentation.
- **Full pipeline** — runs code generation → documentation → tests in sequence.
- **Interactive CLI** (`inference/entry_point.py`) — starts with the ASCII banner, guides
  first-run API key/model setup, keeps a conversation thread, and prints checklists.
- **Model-agnostic LLM client** (`backend/llm/llm_client.py`) — validates inputs and
  initializes any installed LangChain provider from `provider:model`.
- **Tool-using agents** — file creation/reading/editing, directory listing, checklist
  tracking, chain-of-thought printing, and Docker execution.
- **Hardened code execution** — network-isolated, read-only, resource-limited Docker
  containers for Python, JavaScript, TypeScript, shell, Go, Rust, and Java.
- **Workspace safety** — all file operations are confined to `generated/`, path traversal
  is blocked, and stale workspace directories are cleaned up automatically (Going to update for other users to run inside their own files).
- **Conversational memory** — LangGraph `InMemorySaver` checkpoints keyed by a per-session
  thread ID, with `messages` carried through the graph state.
- **Document ingestion & retrieval modules** — PDF/DOCX/TXT/MD loaders, recursive text
  splitting, Gemini embeddings, and ChromaDB storage/search are available under
  `backend/ingestion/` and `backend/retrieval/` (not yet wired into the CLI workflow).

---

## 🧠 Architecture & workflow

### 1. Inference entry point (`inference/entry_point.py`)

The async CLI entry point manages the user session:

- Prints the ASCII banner (`inference/banner.py`).
- Loads `.env` and checks that both an API key and `MODEL` are configured. If not, it runs
  the setup flow and persists values to `.env`.
- Generates a UUID `thread_id` used as the LangGraph checkpointer config.
- Shows a three-option menu:
  1. Chat with Oh My Code Agent
  2. Setup API keys and model
  3. Exit
- Streams graph updates with `graph.astream(..., stream_mode="values")`, prints errors,
  and renders the final checklist labelled with the agent that produced it (coding, plus
  testing when the test writer ran).

### 2. Workflow orchestration (`workflow/workflow.py`)

`Workflow` builds and compiles LangGraph `StateGraph` graphs with `InMemorySaver` and
calls `cleanup_old_workspaces("generated", max_age_seconds=3600)` on startup. The
`execute_workflow(agent_name)` options are:

- **Option 1** — Code Generator (`generate_code`)
- **Option 2** — Documentation Writer (`write_documentation`)
- **Option 3** — Test Writer (`write_tests`)
- **Option 4** — Full pipeline (`generate_code → write_documentation → write_tests`)
- **Option 5** — Orchestrator node (`orchestrate`), intended to route requests to the
  coding or testing agent at runtime. The CLI currently selects this option for chat.

### 3. Agents (`backend/agents/`)

- **`CodingAgent`** — async tool-calling loop (up to 20 iterations) using streaming LLM
  responses. Binds file tools, `run_code`, checklist tools, and `tool_thought`. Tracks
  created files in `generated_files` and formats provider errors via `GeminiErrors`.
- **`TestWriter`** — async tool-calling loop for authoring tests. Receives
  `generated_files` from state, reads source files, writes tests, optionally runs them in
  Docker, and can patch confirmed source bugs with `edit_file`. Its progress steps live in
  its own `test_checklist`, so it never overwrites the coding agent's `checklist`.
- **`DocumentationWriter`** — invokes the LLM with the generated code and returns concise
  documentation in `docs`.
- **`OrchestratorAgent`** — referenced by workflow option `5`; note the source module
  `backend/agents/orchestrator_agent.py` is not present in this checkout (see
  Current status below).

### 4. Graph state (`backend/state/state.py`)

`State` is a `TypedDict` with:

- `task` — the user request
- `code` — generated code or final summary
- `docs` — generated documentation
- `checklist` — list of `{"step": str, "done": bool}` items owned by the coding agent
- `test_checklist` — list of `{"step": str, "done": bool}` items owned by the test writer
- `messages` — LangGraph message list with `add_messages`
- `error` — formatted error message, if any
- `generated_files` — list of files created by the agents (used by the test writer)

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

### 6. Prompts (`backend/prompts/`)

- `code_prompt/code_prompt.py` — instructs the coding agent to call `tool_thought` before
  every action, inspect the workspace with `run_ls`/`read_file`, plan with `add_step`, put
  each class in its own file, create files with `create_code_file`, verify with `run_code`,
  fix failures with `edit_file` (up to 3 attempts per issue), and finish with a summary.
- `test_code_prompt/tester_prompt.py` — instructs the test writer to read source files,
  create one test file per class, run tests in the sandbox, diagnose failures, fix tests
  (or confirmed source bugs) with `edit_file`, and report coverage with
  `display_covered_testing`.
- Both prompts enforce live chain-of-thought output and a 20-tool-call limit.

---

## 🛠️ Tools & hardened sandbox

### File tools — `CodeTool` (`backend/tools/create_code_file.py`)

All paths are resolved inside the workspace (`generated/` by default); `..` and absolute
paths escaping the workspace are rejected.

| Tool | Purpose |
|---|---|
| `create_code_file(filename, code)` | Create or overwrite a file with complete source code |
| `read_file(filename)` | Read a workspace file |
| `edit_file(filename, old_code, new_code)` | Replace a unique snippet in an existing file |
| `run_ls(directory_path=".")` | List files and directories inside the workspace |
| `display_covered_testing(test_cases)` | Format covered test cases as a numbered list |

### Execution tool — `CodeExecutionTool` (`backend/tools/execute_code.py`)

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
characters.

### Coordination tools

- **`ChecklistTool`** (`backend/tools/checklist_tools.py`) — `add_step`,
  `complete_step`, and `format_checklist` for user-visible progress tracking.
- **`ThoughtTool`** (`backend/tools/tool_thought.py`) — `tool_thought` prints the agent's
  reasoning to the terminal (`THOUGHT: ...`) before each action.

### Workspace cleanup — `backend/clean_old_files/clean_old_files_ttl.py`

`cleanup_old_workspaces` deletes session directories under `generated/` older than the TTL
(one hour by default) when a workflow starts.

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

---

## 📁 Project structure

```text
DevBuddy/
├── inference/
│   ├── banner.py                    # ASCII banner (title + Erlich Bachman)
│   └── entry_point.py               # async interactive CLI entry point
├── workflow/
│   └── workflow.py                  # LangGraph workflow orchestration
├── backend/
│   ├── agents/
│   │   ├── coding_agent.py          # code generation with tool calling
│   │   ├── documentation_write.py   # documentation writing agent
│   │   └── test_writer.py           # unit test writing agent
│   ├── api_errors/
│   │   └── gemini_errors.py         # provider error map & readable formatting
│   ├── clean_old_files/
│   │   └── clean_old_files_ttl.py   # stale workspace cleanup
│   ├── ingestion/                   # loaders, text splitter, embeddings
│   ├── llm/
│   │   └── llm_client.py            # provider-agnostic LangChain LLM client
│   ├── prompts/
│   │   ├── code_prompt/             # coding agent system prompt
│   │   └── test_code_prompt/        # test writer system prompt
│   ├── retrieval/
│   │   └── vector_store.py          # ChromaDB vector storage and search
│   ├── state/
│   │   └── state.py                 # shared LangGraph state TypedDict
│   ├── tests/    
                                        # pytest suite (13 test modules)
│   └── tools/
│       ├── checklist_tools.py       # checklist tools
│       ├── create_code_file.py      # file tools (CodeTool)
│       ├── execute_code.py          # Docker sandbox execution tool
│       └── tool_thought.py          # chain-of-thought terminal output tool
├── src/
│   ├── devbuddy/                    # package source
│   └── *.cpp                        # C++ provider sketches
├── generated/                       # default agent workspace (runtime output)
├── pyproject.toml                   # project metadata & dependencies (uv)
├── requirements.txt                 # pinned dependencies
└── README.md
```

---

## 🛠️ Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.13 (requires >= 3.11) |
| Agent orchestration | LangGraph (`StateGraph`, `InMemorySaver`, async streaming) |
| LLM framework | LangChain (`init_chat_model`, tool calling) |
| Models | Provider-agnostic: Google Gemini, DeepSeek, OpenAI, Anthropic, etc. |
| Vector database | ChromaDB |
| Embeddings | Google Gemini embeddings (`google-genai`) |
| Sandboxed execution | Docker (ephemeral, network-isolated, read-only containers) |
| Testing | pytest |
| Packaging | uv / `pyproject.toml` |

---

## 🚀 Getting started

### Requirements

- Python 3.13 (3.11+ supported by `pyproject.toml`)
- Docker (for sandboxed code execution)
- An API key for your chosen LLM provider
- The matching LangChain provider package (`langchain-google-genai` and
  `langchain-deepseek` are included; install others such as `langchain-openai` or
  `langchain-anthropic` if you use those providers)

### Install

```bash
git clone https://github.com/GeorgiosMavropoulos/DevBuddy
cd DevBuddy
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or, if you use uv:

```bash
uv sync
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
not set. Setup option 2 in the CLI prompts for a key and model and saves them to `.env`.

### Run

```bash
python -m inference.entry_point
```

or with uv:

```bash
uv run python -m inference.entry_point
```

Inside the CLI, choose **1** to chat with the agent, **2** to change the API key/model, or
**3** to exit. Agents print live chain-of-thought lines (`THOUGHT: ...`) and a checklist as
they work.

---

## 🧪 Tests

The test suite lives in `backend/tests/` and covers:

| Test File | Covers |
|---|---|
| `test_agents.py` | Coding, documentation, and test-writing agents (async streaming) |
| `test_embeddings.py` | Embedding initialization, batching, and API error handling |
| `test_entry_point.py` | CLI menu, setup flow, config checks, and exit handling |
| `test_gemini_errors.py` | Provider error mapping and readable formatting |
| `test_llm_client.py` | LLM client argument validation |
| `test_llm_providers.py` | `provider:model` parsing and provider switching |
| `test_loaders.py` | File validation and PDF/DOCX/text/markdown loading |
| `test_prompts.py` | Code and test-writer system prompts |
| `test_splitter.py` | Chunk validation and recursive splitting |
| `test_state.py` | Shared LangGraph state structure |
| `test_tool_thought.py` | Chain-of-thought terminal output tool |
| `test_tools.py` | File safety, path traversal, Docker flags, and language runtimes |
| `test_vector.py` | ChromaDB initialization and validation, chunk IDs, store/retrieve |

Run them with:

```bash
pytest -v
```

Current verified run (excluding the stale entry-point module, see below):

```bash
pytest -v --ignore=backend/tests/test_entry_point.py
# 79 passed
```

---

## ⚠️ Current status

- **Missing orchestrator module:** `workflow/workflow.py` imports
  `backend.agents.orchestrator_agent` for option `5`, and `inference/entry_point.py`
  selects option `5` for chat. The source file `backend/agents/orchestrator_agent.py` is
  not present in this checkout (it exists on `feature/update-flow-with-orchastrator`), so
  importing the workflow/CLI and running the full test suite currently fail with
  `ModuleNotFoundError: No module named 'backend.agents.orchestrator_agent'`.
- **Stale CLI tests:** `backend/tests/test_entry_point.py` still targets the previous
  five-option agent menu (`print_agent_menu`, `/bye`) instead of the current three-option
  menu, so those tests fail once the orchestrator import is resolved.
- **RAG not wired in:** ingestion and retrieval modules exist and pass unit tests, but no
  agent or workflow node currently calls them.
