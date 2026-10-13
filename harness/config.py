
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