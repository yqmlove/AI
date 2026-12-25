"""OpenAI client. The key is read from the environment or from a .env file in the project directory
(never from code). Set OPENAI_BASE_URL to send requests through a proxy or gateway instead."""

import os


def make_client():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (put it in .env or export it)")
    from openai import OpenAI
    return OpenAI(timeout=120, max_retries=3)
