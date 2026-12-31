# Agent Harness

A from-scratch implementation of a ReAct-style coding agent that runs in the terminal. The agent can read and write files, execute shell commands, run git operations, search the web, query an internal knowledge base, and remember context across sessions.

## What it does

**ReAct loop** — For each user message the agent reasons, calls tools, observes results, and repeats until it has enough information to respond. A configurable step budget (default: 45 rounds) prevents runaway loops.

**Tools**
| Tool | Description |
|---|---|
| `read` / `write` / `list` / `mkdir` / `delete` | Filesystem operations, sandboxed to `./workspace/`. Harness-managed files (`AGENTS.md`, `plan.md`, `status.json`) are blocked from direct writes or deletes — their dedicated tools must be used instead. |
| `git_status` / `git_diff` / `git_log` / `git_commit` / `git_checkout` / `git_branch` | Git operations on the workspace repo |
| `bash` | Arbitrary shell commands with a configurable allow/deny list |
| `web_search` | Web search via the Tavily API |
| `recall` | Semantic search over the internal knowledge corpus |
| `remember` | Write durable notes to the agent's persistent memory file |
| `create_plan` | Create a structured `plan.md` with a goal and task list; initialises `status.json` |
| `update_plan` | Edit an existing plan task (text, verification command, notes) |
| `update_task_status` | Mark a task `pending` / `in_progress` / `done` / `blocked` with optional evidence |
| `spawn_subagent` | Delegate a subtask to an isolated sub-agent running its own ReAct loop |

**Persistent memory (AGENTS.md)** — The agent maintains a `workspace/AGENTS.md` file across sessions. It can call `remember()` mid-session to write facts, decisions, gotchas, and active tasks. On exit, a consolidation step rewrites the file with the full session's learnings.

**RAG knowledge base** — The `knowledge/` directory holds internal Markdown documents (conventions, architecture decisions, incident post-mortems, runbooks). These are chunked, embedded via the NVIDIA NIM embedding API, and stored in a local ChromaDB index. The `recall` tool queries this index using semantic search.

## Project layout

```
harness/
├── agent.py              # Entry point: conversation loop, memory lifecycle
├── config.py             # All runtime configuration knobs
├── planning.py           # plan.md CRUD + create_plan / update_plan / update_task_status tools
├── progress.py           # Mutable task state (status.json) + append-only execution log (progress.jsonl)
├── verification.py       # Task-level done-verification logic used by the Ralph loop
├── ralph.py              # Ralph loop: runs the agent until all plan tasks are verified done
├── subagents.py          # spawn_subagent tool + isolated sub-agent ReAct loop
├── retry.py              # Retry helpers for transient API errors
├── rag_index.py          # CLI entry point: build / rebuild the RAG index
├── tools/
│   ├── registry.py       # @tool decorator, schema generation, dispatch
│   ├── filesystem.py     # read / write / list / mkdir / delete (harness-managed files protected)
│   ├── git.py            # git_* tools
│   ├── bash.py           # bash tool with allow/deny policy
│   └── web_search.py     # web_search tool (Tavily)
├── memory/
│   └── agents_md.py      # AGENTS.md load / save / remember() tool
├── context/
│   ├── compactor.py      # Compacts conversation history when token budget is exceeded
│   └── offloader.py      # Offloads large tool outputs to disk to keep context lean
├── rag/
│   ├── helpers.py        # NVIDIA NIM embedding API (passage + query modes)
│   ├── indexer.py        # Corpus chunker + ChromaDB index builder
│   └── recall.py         # recall() tool: semantic search over the index
└── prompts/
    ├── system.txt                # Main system prompt
    ├── subagent.txt              # System prompt for sub-agents
    ├── compaction.txt            # Prompt used during context compaction
    └── session_end_memory.txt    # End-of-session memory consolidation prompt
knowledge/                # Internal docs corpus (indexed for RAG)
workspace/                # Sandboxed working directory (git repo)
└── .ralph/
    ├── status.json       # Current task statuses (managed by update_task_status)
    ├── status.json.lock  # Cross-process lock for status.json writes
    └── progress.jsonl    # Append-only execution evidence log
```

## Quick start

### 1. Clone and set up the environment

```bash
git clone <repo-url>
cd agent-harness
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```
NVIDIA_API_KEY=          # NVIDIA NIM key — used for the chat model
NVIDIA_EMBED_API_KEY=    # NVIDIA NIM key — used for RAG embeddings
TAVILY_API_KEY=          # Tavily key — used for web search
TYPE_SAFE_API_KEY=       # TypeSafe key — used by Ralph to evaluate task completion
```

- Get an NVIDIA NIM API key at [build.nvidia.com](https://build.nvidia.com)
- Get a Tavily API key at [app.tavily.com](https://app.tavily.com)
- Get a TypeSafe API key at [typesafe.ai](https://typesafe.ai)

### 3. Build the RAG index

This only needs to be run once, or whenever the `knowledge/` corpus changes:

```bash
python -m harness.rag_index
```

### 4. Run the agent

```bash
python -m harness.agent
```

Type your message and press Enter. Type `quit`, `exit`, or `q` to end the session. On exit the agent automatically consolidates everything it learned into `workspace/AGENTS.md`.

```
Using MODEL "openai/gpt-oss-20b". Type 'quit' to exit.
You > what's in the knowledge base?
agent > ...
You > quit
Consolidating memory...
Memory updated.
Exiting...
```

## Configuration

All knobs live in `harness/config.py`:

| Setting | Default | Description |
|---|---|---|
| `MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Chat model served via NVIDIA NIM |
| `STEP_BUDGET` | `45` | Max tool-call rounds per user turn |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Default web search results returned |
| `RAG_CORPUS_PATH` | `knowledge` | Directory of documents to index |
| `RAG_INDEX_PATH` | `.rag_index` | ChromaDB persistent storage path |
| `RAG_CHUNK_SIZE` | `500` | Chunk size in tokens (approx.) |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap between adjacent chunks (tokens) |
| `RAG_DEFAULT_RESULTS` | `5` | Default recall results returned |
| `DENY_LIST` | `{rm, dd, sudo, mkfs, mv}` | Blocked shell commands |
| `ALLOW_LIST` | `{}` (permissive) | If non-empty, only these commands are allowed |
| `BASH_TIMEOUT` | `60` | Shell command timeout in seconds |
| `COMPACTION_THRESHOLD` | `60000` | Token count that triggers context compaction |
| `COMPACTION_KEEP_RECENT` | `3` | Number of recent messages preserved during compaction |
| `OFFLOAD_THRESHOLD_TOKENS` | `1000` | Tool output token count above which the response is offloaded to disk |
| `PLAN_FILENAME` | `plan.md` | Name of the plan file inside the workspace |
| `PLAN_REMINDER_INTERVAL` | `2` | How many turns between automatic plan reminders injected into context |
| `PLAN_INJECTION_MAX_CHARS` | `5000` | Max characters of plan text injected as a reminder |
| `RALPH_MAX_CONTINUATIONS` | `10` | Max "continue" loops Ralph will drive before giving up |
| `RALPH_CONTINUATION_PROMPT` | `"continue"` | Prompt sent to the agent at the start of each Ralph continuation |
| `TYPE_SAFE_MODEL` | `jev-latest` | TypeSafe judgment model used by Ralph to evaluate task completion |
| `TYPE_SAFE_BASE_URL` | `https://api.typesafe.ai` | TypeSafe API endpoint |
| `TYPE_SAFE_AMBIGUOUS_LO` | `0.30` | Confidence below this is treated as NOT_DONE |
| `TYPE_SAFE_AMBIGUOUS_HI` | `0.70` | Confidence above this is treated as DONE; between the two thresholds is logged and defaulted to NOT_DONE |
| `SUBAGENT_STEP_BUDGET` | `25` | Max tool-call rounds per sub-agent turn |
| `SUBAGENT_MODEL` | `qwen3.5-0.8b:latest` | Model used for sub-agents (served via local Ollama) |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Base URL for the Ollama API used by sub-agents |

## Security notes

- All file operations are sandboxed to `./workspace/`. Path traversal attempts are rejected.
- Shell commands are checked against `ALLOW_LIST` / `DENY_LIST` on every segment of a chained command (e.g. `pip install foo && rm -rf /` gets both `pip` and `rm` checked).
- `DENY_LIST` wins on conflict — if a command appears on both lists it is always rejected.
