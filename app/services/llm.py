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
    """schema = a Pydantic class (e.g. CVData). When given, the reply is forced to JSON."""
    global _client
    _client = _client or genai.Client(api_key=_env("GEMINI_API_KEY"))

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
        raise RuntimeError("Gemini returned an empty response (blocked by internet)")
    return response.text