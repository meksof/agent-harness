from ollama import chat
from harness.tools import registry
from harness.memory import load_agents_md

# MODEL = "qwen2.5-coder-7b:latest"
MODEL = "qwen2.5-coder:14b-instruct-q4_K_M"

SYSTEM_PROMPT = """
You are a coding assistant running in a terminal, helping a developer with software engineering tasks.

Be concise. Prefer short, direct answers over long ones. When the user asks for code, return the code with minimal explanation unless they ask for more.

When returning code, use fenced code blocks and specify the language.

You have access to five filesystem tools — read, write, list, mkdir, delete — operating on a workspace directory. Use them whenever a task involves reading, modifying, or organizing files. Paths are relative to
the workspace root. Prefer reading and writing real files over describing them in conversation.
You also have six git tools — git_status, git_diff, git_log, git_commit, git_checkout, git_branch — for versioning your work. The workspace is already initialized as a git repo. Use git to:
- Commit frequently. Small, focused commits are easier to roll back.
- Commit before doing anything risky (large rewrites, deleting files, restructuring). A commit before the risky step gives you a recovery point.
- Write meaningful commit messages — describe what changed and why, in the present tense (e.g., "add user authentication module").
- Branch experiments. When trying an alternative approach, create a branch first so the main line of work stays intact.

When updating AGENTS.md, preserve the existing structure (the section headings). Add to the relevant section instead of replacing the whole file. If the section starts with a parenthetical hint like "(What is
this project?)", replace the hint with real content as you fill it in.
"""

def run():
    """
    Run the agent conversation loop until the user decides to exit.
    """

    agent_md = load_agents_md()

    # The conversation history.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": agent_md}
    ]

    print("Agent ready. Type 'quit' to exit.")

    while True:
        # 1. Get input from user
        user_input = input("You > ").strip()

        # 2. Check if the user wants to exit
        if user_input in {"quit", "exit", "q"}:
            print("Exiting...")
            break

        # skip empty lines
        if not user_input:
            continue

        # 3. Append user input to messages
        messages.append({"role": "user", "content": user_input})

        # 4. Call the model to get a response and the available tools
        response = chat(
            model=MODEL,
            messages=messages,
            tools=registry.get_schemas(),
        )

        message = response.message
        # if the model asked for a tool, handle it before facing the user with the result
        if message.tool_calls:
            # step 1: record tool message to the conversation history, 
            # so the upcoming tool-result messages can be referenced.
            messages.append(message)

            # step 2: Run each requested tool and record its result to the conversation history
            for tool_call in message.tool_calls:
                
                tool_name = tool_call.function.name
                tool_args = tool_call.function.arguments

                # Call the tool and get the result
                tool_result = registry.dispatch(tool_name, tool_args)

                # Append the tool's result to messages as an assistant message
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.get("id"),
                    "content": tool_result
                })

            # step 3: Recall the model now that the tool results are available, and get its final response to the user.
            response = chat(
                model=MODEL,
                messages=messages,
                tools=registry.get_schemas(),
            )

        # By here, `response` is the model final text response
        # Either from no tool call, or after the tool call and the model's follow-up response.

        # 5. Extract the assistant's reply
        assistant_message = response.message.content or "(no text response - used tools only)"

        # 6. Append assistant's reply to messages
        messages.append(response.message.model_dump(exclude_none=True))

        # 7. Print the assistant's reply
        print(f"Assistant > {assistant_message}")

if __name__ == '__main__':
    run()