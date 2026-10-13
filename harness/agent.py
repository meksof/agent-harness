import os
import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

from harness.tools import registry
from harness.memory import load_agents_md

MODEL = "z-ai/glm-5.3" # 753B-parameter text MoE with DeepSeek-style sparse attention, native FP8 weights, reasoning and tool calling.
MODEL = "qwen/qwen2.5-coder-32b-instruct" # used for coding
MODEL = "openai/gpt-oss-20b" # Smaller Mixture of Experts (MoE) text-only LLM for efficient AI reasoning and math
# MODEL = "poolside/laguna-xs-2.1" # Efficient 33B MoE for local, long-horizon agentic coding and terminal tasks

# Maximum number of tool-call rounds per user turn.
STEP_BUDGET = 25

# The synthetic system message injected when the step budget is exceeded.
# It tells the model why it's being asked to stop and what shape its
# response should take.
BUDGET_HIT_MESSAGE = """\
You've reached the step budget for this turn (25 tool calls). Do not make
any more tool calls. Instead, respond directly to the user with:

1. What you accomplished in this turn.
2. What remains to be done.
3. What the user should ask next to continue the work.

Your response will be the final message for this turn. The user will
reply to it and you can continue from there.
"""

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

        # Full ReAct dispatch loop — replaces the single-round dispatch
        step_count = 0
        while True:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=registry.get_schemas(),
            )
            message = response.choices[0].message

            if not message.tool_calls:
                break

            if step_count >= STEP_BUDGET:
                messages.append({"role": "system", "content": BUDGET_HIT_MESSAGE})
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=registry.get_schemas(),
                    tool_choice="none",
                )
                message = response.choices[0].message
                break

            messages.append(message)

            for call in message.tool_calls:
                arguments = json.loads(call.function.arguments)
                result = registry.dispatch(call.function.name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

            step_count += 1

        # After the loop: `message.content` should have real text. If it
        # doesn't, something unexpected happened (rare API edge case or a
        # bug in the loop termination logic). Raise loudly rather than
        # silently substituting a placeholder — silent fallbacks hide real
        # problems and were exactly the 3.3 None-content workaround we're
        # now removing.
        if not message.content:
            raise RuntimeError(
                "Loop terminated but message.content is empty. "
                "This shouldn't happen — check the API response and the "
                "termination logic."
            )

        assistant_text = message.content

        messages.append({"role": "assistant", "content": assistant_text})

        print(f"\nagent > {assistant_text}\n")

if __name__ == '__main__':
    run()