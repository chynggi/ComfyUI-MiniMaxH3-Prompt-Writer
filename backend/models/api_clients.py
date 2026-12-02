"""Official provider SDK clients (openai, google-genai), imported lazily.

Importing lazily keeps the ComfyUI extension loadable before its requirements are
installed; the first API request then reports what is missing.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from .contract import ModelError


def _sdk_missing(package: str) -> ModelError:
    return ModelError(
        "API_SDK_MISSING",
        f"The {package} Python package is not installed. Run: pip install -r requirements.txt",
        {"package": package},
    )


def build_openai_client(
    base_url: str,
    api_key: str,
    *,
    user_agent: str,
    timeout: float,
    extra_headers: dict[str, str] | None = None,
) -> Any:
    try:
        import openai
    except ImportError as error:
        raise _sdk_missing("openai") from error
    return openai.OpenAI(
        base_url=base_url,
        # The SDK insists on a key; local servers without authentication ignore the placeholder.
        api_key=api_key or "unused",
        max_retries=0,
        timeout=timeout,
        default_headers={"User-Agent": user_agent, **(extra_headers or {})},
    )


def split_gemini_base_url(base_url: str) -> tuple[str, str]:
    """Split ``https://host/v1beta`` into the SDK's ``base_url`` and ``api_version``."""
    parsed = urlsplit(base_url)
    prefix, _, version = parsed.path.rstrip("/").rpartition("/")
    return f"{parsed.scheme}://{parsed.netloc}{prefix}", version


def build_gemini_client(
    base_url: str,
    api_key: str,
    *,
    user_agent: str,
    api_revision: str,
    timeout: float,
) -> Any:
    try:
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise _sdk_missing("google-genai") from error
    root, version = split_gemini_base_url(base_url)
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            base_url=root,
            api_version=version,
            headers={"User-Agent": user_agent, "Api-Revision": api_revision},
            timeout=int(timeout * 1000),
            # Writer never retries on its own: a rate limit or outage is reported as is.
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
