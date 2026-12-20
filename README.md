# Oh-My-Code 🧑‍💻

### Your AI-powered multi-agent companion for code generation, documentation, testing, and retrieval.
Oh-My-Code takes a software task in plain language, for example *"write a Pacman game trained with Q-learning"*, and uses Google Gemini to turn it into working code. 
The model does not just print code: it calls a **tool** that creates the source file on disk. Separate agents can then document the code and write unit tests for it.

It combines **Retrieval-Augmented Generation (RAG)**, multi-agent orchestration via **LangGraph**, conversational memory, code execution sandboxes, and comprehensive testing and evaluation workflows to provide context-aware assistance.

---

## ✨ What it does

- **Code Generator agent** writes code for your task in the language you ask for (or picks one for you).
- **Documentation Writer agent** reads generated code and writes concise documentation.
- **Test Writer agent** writes unit tests for generated code.
- **Full pipeline** runs all three in sequence: code → documentation → tests.
- **Interactive CLI** (`inference/entry_point.py`) where you type a task, pick an agent, and see execution results and checklists.
- **Document ingestion** — Upload and process files such as PDF, Markdown, TXT, DOCX, and source code.
- **Semantic search & RAG** — Embeddings and ChromaDB vector search to ground responses in project context.
- **Conversational memory** — Maintain context across turns using LangGraph checkpointers.

---

## 🧠 Architecture & Workflow

### 1. Inference Entry Point (`inference/entry_point.py`)
The interactive CLI entry point manages user sessions:
- Prompts the user for a software task description and agent option (`1` to `4`).
- Generates a unique thread ID using `uuid` for state checkpointing.
- Invokes the compiled LangGraph workflow and displays execution status and checklists.

### 2. Workflow Orchestration (`workflow/workflow.py`)
`Workflow` builds and compiles LangGraph `StateGraph` graphs with in-memory checkpointing (`InMemorySaver`) and automatic workspace cleanup (`cleanup_old_workspaces`):
- **Option 1**: Code Generator (`generate_code`)
- **Option 2**: Documentation Writer (`write_documentation`)
- **Option 3**: Test Writer (`write_tests`)
- **Option 4**: Full Pipeline (`generate_code → write_documentation → write_tests`)

---

## 📝 Code Writing, Prompts, Execution & Testing Lifecycle

DevBuddy integrates a structured end-to-end lifecycle for AI-driven development:

1. **Prompt Management (`backend/prompts/`)**:
   - Specialized system prompts (such as `code_prompt.py` and `tester_prompt.py`) guide the LLM to reason step-by-step, generate robust and modular code, include error handling, and adhere to clean documentation standards.
2. **Code Writing & File Management (`backend/tools/create_code_file.py`)**:
   - Agents are bound with tools like `create_code_file` and `edit_file` to write or patch source files securely inside the workspace directory (`generated/`), preventing path traversal and ensuring clean state synchronization between agents.
3. **Sandboxed Code Execution (`backend/tools/execute_code.py`)**:
   - Generated code files across multiple languages (`.py`, `.js`, `.ts`, `.sh`, `.go`, `.rs`, `.java`) are executed inside isolated, hardened **Docker sandboxes**.
   - Ensures complete security through network isolation (`--network none`), strict resource constraints (`512MB` RAM, `1` CPU), read-only root filesystems, ephemeral containers (`--rm`), and unprivileged execution users.
4. **Testing & Quality Assurance (`backend/tests/`)**:
   - Automated unit test generation via the `TestWriter` agent combined with a robust 62-test pytest suite guaranteeing reliability across ingestion, retrieval, state management, and tool execution.

---

## 🛡️ Code Execution Tools & Hardened Sandbox

- **`CodeTool`**: Safe file creation, reading, editing, and test summary formatting confined within `generated/`.
- **`CodeExecutionTool`**: Multi-language execution via Docker with strict resource, network, and filesystem restrictions.

---

## 🧪 Comprehensive Test Suite

The test suite (`backend/tests/` and `inference/test_entry_point.py`) covers all layers with 62 robust tests:

| Test File | Covers |
|---|---|
| `test_agents.py` | Code generator, documentation writer, and test writer agents |
| `test_embeddings.py` | Embedding client initialization, successful embedding, and API error handling |
| `test_gemini_errors.py` | Gemini API error mapping and user-friendly formatting |
| `test_llm_client.py` | LLM client parameter validation (model name, temperature, API key) |
| `test_loaders.py` | File validation and multi-format document loading (PDF, DOCX, text) |
| `test_prompts.py` | System prompts and prompt templates for code and testing |
| `test_splitter.py` | Text splitter validation, chunking behavior, and error handling |
| `test_state.py` | Shared LangGraph state TypedDict structure |
| `test_tools.py` | Code execution security, path traversal protection, tool outputs, and runtimes |
| `test_vector.py` | ChromaDB vector store initialization, argument validation, chunk IDs, storing, and retrieval |
| `test_entry_point.py` | Interactive CLI entry point behavior and exit handling |

---

## 📁 Project Structure

```text
devbuddy/
├── inference/
│   ├── entry_point.py        # interactive CLI entry point
│   └── test_entry_point.py   # CLI unit tests
├── workflow/
│   └── workflow.py           # LangGraph workflow orchestration & state compilation
├── backend/
│   ├── agents/
│   │   ├── coding_agent.py          # code generation with tool calling
│   │   ├── documentation_write.py   # documentation writing agent
│   │   └── test_writer.py           # unit test writing agent
│   ├── tools/
│   │   ├── create_code_file.py      # file writing and management tool
│   │   ├── execute_code.py          # sandboxed Docker code execution tool
│   │   └── checklist_tools.py       # task checklist formatting
│   ├── prompts/                     # agent system prompts
│   │   ├── code_prompt/             # coding agent prompts
│   │   └── test_code_prompt/        # test writer prompts
│   ├── llm/llm_client.py            # Gemini client with input validation
│   ├── state/state.py               # shared graph state (TypedDict)
│   ├── api_errors/gemini_errors.py  # Gemini error mapping & handling
│   ├── ingestion/                   # loaders, text splitter, embeddings
│   ├── retrieval/vector_store.py    # ChromaDB vector storage and search
│   └── tests/                       # comprehensive pytest test suite (62 tests)
├── src/
│   └── devbuddy/                    # package source files
├── requirements.txt                 # dependencies
└── README.md
```

---

## 🛠️ Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| Agent orchestration | LangGraph |
| LLM framework | LangChain (`langchain-core`, tool calling) |
| Model | Google Gemini (`langchain-google-genai`) |
| Vector database | ChromaDB |
| Sandboxed Execution | Docker (Ephemeral containers, resource & network limits) |
| Testing | pytest (62 tests) |

---

## 🚀 Getting started

### Requirements
- Python 3.13
- Docker (for sandboxed code execution)
- A [Gemini API key](https://aistudio.google.com/apikey)

### Install
```bash
git clone https://github.com/GeorgiosMavropoulos/DevBuddy
cd DevBuddy
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt langgraph langchain langchain-google-genai
```

### Configure
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_api_key
MODEL=gemini-2.5-flash
```

### Run
```bash
python -m inference.entry_point
```

---

## ✅ Tests

```bash
pytest -v
```
