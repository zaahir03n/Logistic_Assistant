"""
LLM wrapper using HuggingFace Router.
This exposes an OpenAI-compatible Chat API.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

HF_CLIENT = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
)

MODEL = "openai/gpt-oss-120b:cerebras"

# Hard limit for chat memory (keep last N messages)
MAX_HISTORY = 4

# keeps only the most recent N chat messages
def trim_history(history: list) -> list:
    """
    Ensures the history never grows beyond MAX_HISTORY messages.
    Keeps the most recent context.
    """
    if len(history) > MAX_HISTORY:
        return history[-MAX_HISTORY:]
    return history

# sends history + user_message to the LLM
def llm_chat(history: list, user_message: str) -> str:
    """
    Sends history + current user message to the LLM.
    Applies memory trimming before calling LLM.
    """
    history = trim_history(history)

    messages = history + [{"role": "user", "content": user_message}]

    resp = HF_CLIENT.chat.completions.create(
        model=MODEL,
        messages=messages
    )

    return resp.choices[0].message.content
