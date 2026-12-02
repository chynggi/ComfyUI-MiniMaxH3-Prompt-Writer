"""Gemini Interactions API request building and stream parsing (pure, no I/O)."""
from __future__ import annotations

import re
from typing import Any

from .contract import ModelError


GEMINI_API_REVISION = "2026-05-20"
THINKING_LEVELS = ("minimal", "low", "medium", "high")

# Levels documented per model (ai.google.dev/gemini-api/docs/interactions/thinking).
# Models missing here (3.5/3.6/3.8/4 families) pass the requested level through.
_SUPPORTED_THINKING_LEVELS: dict[str, tuple[str, ...]] = {
    "gemini-3.1-pro-preview": ("low", "medium", "high"),
    "gemini-3-pro-preview": ("low", "high"),
    "gemini-3-flash-preview": THINKING_LEVELS,
    "gemini-2.5-pro": ("low", "medium", "high"),
    "gemini-2.5-flash": ("low", "medium", "high"),
    "gemini-2.5-flash-lite": ("low", "medium", "high"),
}
_DATA_URI = re.compile(r"^data:(?P<mime>[\w.+-]+/[\w.+-]+);base64,(?P<data>.+)$", re.DOTALL)


def _bare_model_id(model_id: str) -> str:
    return model_id.removeprefix("models/")


def thinking_level_for(model_id: str, requested: str) -> str:
    supported = _SUPPORTED_THINKING_LEVELS.get(_bare_model_id(model_id))
    if supported is None or requested in supported:
        return requested
    if requested not in THINKING_LEVELS:
        return supported[-1]
    rank = THINKING_LEVELS.index(requested)
    for level in supported:
        if THINKING_LEVELS.index(level) >= rank:
            return level
    return supported[-1]


def _image_content(url: str) -> dict[str, Any]:
    match = _DATA_URI.match(url or "")
    if match is None:
        raise ModelError(
            "API_IMAGE_UNSUPPORTED",
            "Gemini requests accept images only as base64 data URIs.",
        )
    return {"type": "image", "data": match["data"], "mime_type": match["mime"]}


def _content_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    parts: list[dict[str, Any]] = []
    for part in content or []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            parts.append({"type": "text", "text": str(part.get("text") or "")})
        elif part.get("type") == "image_url":
            image_url = part.get("image_url")
            parts.append(_image_content(str(image_url.get("url") if isinstance(image_url, dict) else "")))
    return parts


def messages_to_interaction(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    steps: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            system_parts.append(str(message.get("content") or ""))
        elif role == "assistant":
            steps.append({"type": "model_output", "content": _content_parts(message.get("content"))})
        else:
            steps.append({"type": "user_input", "content": _content_parts(message.get("content"))})
    return ("\n\n".join(system_parts) if system_parts else None), steps


def build_payload(model_id: str, messages: list[dict[str, Any]], thinking_level: str) -> dict[str, Any]:
    system, steps = messages_to_interaction(messages)
    payload: dict[str, Any] = {"model": _bare_model_id(model_id)}
    if system is not None:
        payload["system_instruction"] = system
    payload.update({
        "input": steps,
        "stream": True,
        "store": False,
        "generation_config": {
            "thinking_level": thinking_level_for(model_id, thinking_level),
            "thinking_summaries": "none",
        },
    })
    return payload
