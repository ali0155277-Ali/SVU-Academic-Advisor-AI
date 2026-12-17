import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _clean_env(name: str) -> str:
    val = (os.getenv(name) or "").strip().strip('"').strip("'")
    return val if val.isascii() else ""


GEMINI_API_KEY = _clean_env("GEMINI_API_KEY")
GOOGLE_API_KEY = _clean_env("GOOGLE_API_KEY")
API_KEY = GEMINI_API_KEY or GOOGLE_API_KEY

if API_KEY:
    os.environ.setdefault("GEMINI_API_KEY", API_KEY)
    os.environ.setdefault("GOOGLE_API_KEY", API_KEY)


def require_api_key() -> str:
    if not API_KEY:
        raise RuntimeError(
            "Missing API key: set GEMINI_API_KEY or GOOGLE_API_KEY in environment variables."
        )
    return API_KEY