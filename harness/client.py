import os

from dotenv import load_dotenv
from openai import OpenAI

from harness.config import LLM_PROVIDER_URL

load_dotenv()
api_key = os.getenv("NVIDIA_API_KEY")

def create_client() -> OpenAI:
    # One client, reused for every call
    client = OpenAI(
        base_url = LLM_PROVIDER_URL,
        api_key = api_key
    )

    return client
