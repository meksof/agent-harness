# Agent Harness

A from-scratch implementation of a ReAct-style coding agent that runs in the terminal. The agent can read and write files, execute shell commands, run git operations, search the web, query an internal knowledge base, and remember context across sessions.

## What it does

**ReAct loop** — For each user message the agent reasons, calls tools, observes results, and repeats until it has enough information to respond. A configurable step budget (default: 25 rounds) prevents runaway loops.

**Tools**
| Tool | Description |
|---|---|
| `read` / `write` / `list` / `mkdir` / `delete` | Filesystem operations, sandboxed to `./workspace/` |
| `git_status` / `git_diff` / `git_log` / `git_commit` / `git_checkout` / `git_branch` | Git operations on the workspace repo |
| `bash` | Arbitrary shell commands with a configurable allow/deny list |
| `web_search` | Web search via the Tavily API |
| `recall` | Semantic search over the internal knowledge corpus |
| `remember` | Write durable notes to the agent's persistent memory file |

**Persistent memory (AGENTS.md)** — The agent maintains a `workspace/AGENTS.md` file across sessions. It can call `remember()` mid-session to write facts, decisions, gotchas, and active tasks. On exit, a consolidation step rewrites the file with the full session's learnings.

**RAG knowledge base** — The `knowledge/` directory holds internal Markdown documents (conventions, architecture decisions, incident post-mortems, runbooks). These are chunked, embedded via the NVIDIA NIM embedding API, and stored in a local ChromaDB index. The `recall` tool queries this index using semantic search.

## Project layout

```
harness/
├── agent.py              # Entry point: conversation loop, memory lifecycle
├── config.py             # All runtime configuration knobs
├── tools/
│   ├── registry.py       # @tool decorator, schema generation, dispatch
│   ├── filesystem.py     # read / write / list / mkdir / delete
│   ├── git.py            # git_* tools
│   ├── bash.py           # bash tool with allow/deny policy
│   └── web_search.py     # web_search tool (Tavily)
├── memory/
│   └── agents_md.py      # AGENTS.md load / save / remember() tool
├── rag/
│   ├── helpers.py        # NVIDIA NIM embedding API (passage + query modes)
│   ├── indexer.py        # Corpus chunker + ChromaDB index builder
│   └── recall.py         # recall() tool: semantic search over the index
└── prompts/
    ├── system.txt                # Main system prompt
    └── session_end_memory.txt    # End-of-session memory consolidation prompt
knowledge/                # Internal docs corpus (indexed for RAG)
workspace/                # Sandboxed working directory (git repo)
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
```

- Get an NVIDIA NIM API key at [build.nvidia.com](https://build.nvidia.com)
- Get a Tavily API key at [app.tavily.com](https://app.tavily.com)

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
| `MODEL` | `openai/gpt-oss-20b` | Chat model served via NVIDIA NIM |
| `STEP_BUDGET` | `25` | Max tool-call rounds per user turn |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Default web search results returned |
| `RAG_CORPUS_PATH` | `knowledge` | Directory of documents to index |
| `RAG_INDEX_PATH` | `.rag_index` | ChromaDB persistent storage path |
| `RAG_CHUNK_SIZE` | `500` | Chunk size in tokens (approx.) |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap between adjacent chunks (tokens) |
| `RAG_DEFAULT_RESULTS` | `5` | Default recall results returned |
| `DENY_LIST` | `{rm, dd, sudo, mkfs, mv}` | Blocked shell commands |
| `ALLOW_LIST` | `{}` (permissive) | If non-empty, only these commands are allowed |
| `BASH_TIMEOUT` | `60` | Shell command timeout in seconds |

## Security notes

- All file operations are sandboxed to `./workspace/`. Path traversal attempts are rejected.
- Shell commands are checked against `ALLOW_LIST` / `DENY_LIST` on every segment of a chained command (e.g. `pip install foo && rm -rf /` gets both `pip` and `rm` checked).
- `DENY_LIST` wins on conflict — if a command appears on both lists it is always rejected.
