import json
from ollama import chat
from harness.tools import registry

MODEL = "qwen2.5-coder:14b-instruct-q4_K_M"

SYSTEM_PROMPT = """
You are a coding assistant running in a terminal, helping a developer with software engineering tasks.

Be concise. Prefer short, direct answers over long ones. When the user asks for code, return the code with minimal explanation unless they ask for more.

When returning code, use fenced code blocks and specify the language.

You have access to five filesystem tools — read, write, list, mkdir, delete — operating on a workspace directory. Use them whenever a task involves reading, modifying, or organizing files. Paths are relative to
the workspace root. Prefer reading and writing real files over describing them in conversation.
"""

def run():
    """
    Run the agent conversation loop until the user decides to exit.
    """

    # The conversation history.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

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
                tool_args = json.loads(tool_call.function.arguments)

                # Call the tool and get the result
                tool_result = registry.dispatch(tool_name, tool_args)

                # Append the tool's result to messages as an assistant message
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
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
        assistant_message = response.message.content

        # 6. Append assistant's reply to messages
        messages.append(response.message.model_dump(exclude_none=True))

        # 7. Print the assistant's reply
        print(f"Assistant > {assistant_message}")

if __name__ == '__main__':
    run()