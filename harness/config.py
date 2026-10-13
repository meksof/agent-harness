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
MODEL = "openai/gpt-oss-20b" # Smaller Mixture of Experts (MoE) text-only LLM for efficient AI reasoning and math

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