
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

_client = None


def _env(name: str) -> str:
    value = os.getenv(name)

    if not value:
        raise RuntimeError(f"{name} is missing in .env")

    return value


def ask_gemini(prompt: str, schema=None) -> str:
    """
    Send a prompt to Gemini.
    If schema is provided, Gemini returns structured JSON.
    """

    global _client

    if _client is None:
        retry_options = types.HttpRetryOptions(
            attempts=5,
            initial_delay=2.0,
            max_delay=30.0,
            exp_base=2.0,
            jitter=1.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        )

        _client = genai.Client(
            api_key=_env("GEMINI_API_KEY"),
            http_options=types.HttpOptions(
                retry_options=retry_options,
                timeout=120000,
            ),
        )

    config = None

    if schema:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )

    response = _client.models.generate_content(
        model=_env("GEMINI_MODEL"),
        contents=prompt,
        config=config,
    )

    if not response.text:
        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text
