import os
import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

from harness.tools import registry
from harness.memory import load_agents_md

MODEL = "z-ai/glm-5.3"
# MODEL = "qwen/qwen2.5-coder-32b-instruct" # used for coding
# MODEL = "poolside/laguna-xs-2.1" # Efficient 33B MoE for local, long-horizon agentic coding and terminal tasks

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.txt").read_text()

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

    load_dotenv()
    api_key = os.getenv("NVIDIA_API_KEY")


    client = OpenAI(
        base_url = "https://integrate.api.nvidia.com/v1",
        api_key = api_key
    )

    print(f"Using MODEL \"{MODEL}\". Type 'quit' to exit.")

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

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=registry.get_schemas(),
            max_tokens=1024,
        )

        message = response.choices[0].message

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
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=registry.get_schemas(),
                max_tokens=1024
            )

        # By here, `response` is the model final text response
        # Either from no tool call, or after the tool call and the model's follow-up response.

        if not message.content:
            raise RuntimeError(
                "Loop terminated but message.content is empty. "
                "This shouldn't happen — check the API response and the "
                "termination logic."
            )


        # 5. Extract the assistant's reply
        assistant_text = message.content

        # 6. Append assistant's reply to messages
        messages.append({"role": "assistant", "content": assistant_text})

        # 7. Print the assistant's reply
        print(f"Assistant > {assistant_text}")

if __name__ == '__main__':
    run()