from pathlib import Path

"""Runtime configuration for the harness.

All values here are *configuration* — knobs someone using the harness
would adjust without changing behavior code. Deep behavioral constants
(e.g., BUDGET_HIT_MESSAGE, AGENTS_MD_TEMPLATE) stay in their behavior
modules, because they're part of what the harness *is*, not values it
happens to use.
"""
# -- Model configuration --
# The chat completion model the harness calls. Any OpenAI-compatible
# MODEL = "z-ai/glm-5.3" # 753B-parameter text MoE with DeepSeek-style sparse attention, native FP8 weights, reasoning and tool calling.
# MODEL = "qwen/qwen2.5-coder-32b-instruct" # used for coding
# MODEL = "poolside/laguna-xs-2.1" # Efficient 33B MoE for local, long-horizon agentic coding and terminal tasks
# MODEL = "minimaxai/minimax-m3.1-flash" # MiniMax-M3.1-Flash is a native multimodal mixture-of-experts model for coding, agentic workflows, computer use, and cybersecurity.
MODEL = "openai/gpt-oss-20b" # Smaller Mixture of Experts (MoE) text-only LLM for efficient AI reasoning and math

# LLM Provider URL
LLM_PROVIDER_URL = "https://integrate.api.nvidia.com/v1"

# -- Workspace --   
# The workspace directory. All filesystem tools operate inside this;
# the sandbox bind-mounts it; the offloader writes tool outputs into
# a subdirectory (.tool_outputs/) under it.
#
# Defined here (not in filesystem.py) so other modules can import it
# without pulling in the tool registry — avoids a circular import when
# harness/context/offloader.py needs the workspace path.
WORKSPACE: Path = Path("./workspace").resolve()
WORKSPACE.mkdir(exist_ok=True)


# -- ReAct loop bounds --
# Maximum number of tool-call rounds per user turn. When hit, the harness
# forces the model to summarize what it did and hand control back to the
# user. See Lesson 4.4 for the loop's design and behavior.
STEP_BUDGET: int = 25

# -- Web search -- 
# Default number of search results to return per query. The model can
# override this via the max_results argument on the web_search tool.
# Five is a middle ground — enough context to be useful, not so many
# that the response bloats.
WEB_SEARCH_MAX_RESULTS: int = 5

# -- RAG memory --    
# Path to the knowledge corpus (documents to be indexed and retrieved
# from). Lives at project root, not in workspace, so it survives
# workspace clean-slates.
RAG_CORPUS_PATH: str = "knowledge"

# Path to ChromaDB's persistent storage. Also at project root; gitignored
# because it's derived from the corpus and regenerable in seconds.
RAG_INDEX_PATH: str = ".rag_index"

# NVIDIA NIM embeddings endpoint.
NVIDIA_EMBED_URL = "https://integrate.api.nvidia.com/v1/embeddings"

# Model identifier expected by the API.
NVIDIA_EMBED_MODEL = "nvidia/nemotron-3-embed-1b"

# Target chunk size in tokens (approximate). Balances retrieval precision
# (smaller = more precise hits) against context per hit (larger = more
# useful passages).
RAG_CHUNK_SIZE: int = 500

# Overlap between adjacent chunks, in tokens. Smooths the case where
# relevant content straddles a chunk boundary.
RAG_CHUNK_OVERLAP: int = 50

# Default number of results the recall tool returns. The model can
# override this via max_results.
RAG_DEFAULT_RESULTS: int = 5

# -- Bash --
# Allow-list of permitted commands (matched against the first token of
# each chain segment). Empty = permissive: any command not on the
# deny-list is allowed. Populate this to lock the agent down to a known
# set of tools.
ALLOW_LIST: set[str] = {}

# Deny-list of forbidden commands (matched against the first token of
# each chain segment). Empty = no denials. Populate this to block
# specific dangerous commands even in an otherwise-permissive setup.
#
# Precedence: DENY_LIST wins on conflict. If a command is on both lists,
# it is rejected. This "fail closed" behavior matches production security
# policy standards (AWS IAM, firewalls, SELinux, etc.).
DENY_LIST: set[str] = {"rm", "dd", "sudo", "mkfs", "mv"}

# Characters that separate chained commands in bash. We check the first
# token of every segment, so `pip install foo && rm -rf /` gets both
# `pip` and `rm` checked, not just `pip`.
_CHAIN_SEPARATORS = ("&&", "||", ";", "|")

# -- Tool timeouts (seconds) --
# Per-command execution timeouts. Longer for bash (covers real work like
# installs) than for git (should always be fast on a local repo).
BASH_TIMEOUT: int = 60
GIT_TIMEOUT: int = 10

# -- Context management --        
# Token threshold at which the harness compacts the message history.
# Chosen to leave headroom below common context limits (128K) for the
# summarization call itself plus the next turn.
# Production systems typically calculate this as a percentage of the
# model's context window (e.g., 60% of ctx_window) so the same code
# adapts across models with different limits. We use a fixed value here
# for teaching — one number in config, easy to reason about and adjust.
COMPACTION_THRESHOLD: int = 60_000

# Number of recent user+assistant exchanges (including their tool
# results) to preserve verbatim after compaction. Everything older
# gets summarized. Small enough that summarization is meaningful,
# large enough that in-flight work isn't lost.
COMPACTION_KEEP_RECENT: int = 3

# -- Tool call offloading -- 
# Threshold above which a tool output gets offloaded to disk instead of
# landing fully in context. Approximate — measured in characters at a
# rough 4-chars-per-token conversion. Below this size, tool outputs pass
# through unchanged; above it, only a head and tail remain in context
# and the full output lands in workspace/.tool_outputs/.
#
# Fixed value across all tools for teaching. Production systems usually
# tune per-tool: web_search returns are designed to be ~1-2k tokens
# and a low threshold offloads all of them; bash outputs are more
# variable and a lower threshold makes sense. Same code shape — just
# a lookup table instead of one constant.
OFFLOAD_THRESHOLD_TOKENS: int = 1_000

# When an output IS offloaded, keep this many tokens at the start and
# at the end. Head + tail captures the case where value lives at
# either end (setup lines vs. summary lines). The middle is where
# bulk log output usually sits — that's what we send to disk.
OFFLOAD_HEAD_TOKENS: int = 300
OFFLOAD_TAIL_TOKENS: int = 300

# -- Planning support -- 
# The name of the plan file inside the workspace. Kept as a constant
# (not user-configurable per session) so the model can be told about
# the exact filename in the system prompt.
PLAN_FILENAME: str = "plan.md"

# How often (in assistant turns) the harness injects a reminder to
# update the plan. Only fires when plan.md exists and has at least
# one open item. Same shape as compaction firing on a threshold —
# harness owns when, model owns what.
#
# Lower = more nagging but tighter plan freshness. Higher = quieter
# but more plan drift. 2 allows it to trigger constantly for updates: plans stay fresh within
# a small window of turns, without spamming every turn.
PLAN_REMINDER_INTERVAL: int = 2

# Maximum characters to inject from plan.md at session start. Plans
# rarely get near this — a normal plan is a few hundred chars. This
# just caps a pathological case (someone accidentally pipes a huge
# file into plan.md, session start would otherwise inject the whole
# thing). At 4 chars/token, ~5000 chars ≈ 1250 tokens.
PLAN_INJECTION_MAX_CHARS: int = 5000