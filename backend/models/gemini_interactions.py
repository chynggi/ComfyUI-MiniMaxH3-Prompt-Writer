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
# Adjustable safety filters and block thresholds (ai.google.dev/gemini-api/docs/safety-settings).
# "off" is the provider default for Gemini 2.5+, so it is never sent.
SAFETY_CATEGORIES = ("harassment", "hate_speech", "sexually_explicit", "dangerous_content", "jailbreak")
SAFETY_THRESHOLDS = ("off", "block_only_high", "block_medium_and_above", "block_low_and_above")
_DATA_URI = re.compile(r"^data:(?P<mime>[\w.+-]+/[\w.+-]+);base64,(?P<data>.+)$", re.DOTALL)


def _bare_model_id(model_id: str) -> str:
    return model_id.removeprefix("models/")


def _supported_levels(model_id: str) -> tuple[str, ...] | None:
    bare = _bare_model_id(model_id)
    # Dated snapshots and suffixed variants ("-preview-09-2025", "-customtools")
    # follow their base model; the longest matching base wins.
    for base in sorted(_SUPPORTED_THINKING_LEVELS, key=len, reverse=True):
        if bare == base or bare.startswith(base + "-"):
            return _SUPPORTED_THINKING_LEVELS[base]
    return None


def thinking_level_for(model_id: str, requested: str) -> str:
    supported = _supported_levels(model_id)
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


def normalize_safety_settings(value: Any) -> dict[str, str]:
    """Validate a category -> threshold mapping; drop "off" entries and order by category."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ModelError("API_SAFETY_SETTING_INVALID", "Gemini safety settings must be an object.")
    for category, threshold in value.items():
        if category not in SAFETY_CATEGORIES:
            raise ModelError("API_SAFETY_SETTING_INVALID", "Unknown Gemini safety category.")
        if not isinstance(threshold, str) or threshold not in SAFETY_THRESHOLDS:
            raise ModelError("API_SAFETY_SETTING_INVALID", "Unknown Gemini safety threshold.")
    return {
        category: value[category]
        for category in SAFETY_CATEGORIES
        if category in value and value[category] != "off"
    }


def build_payload(
    model_id: str,
    messages: list[dict[str, Any]],
    thinking_level: str,
    safety_settings: dict[str, str] | None = None,
) -> dict[str, Any]:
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
    if safety_settings:
        payload["safety_settings"] = [
            {"type": category, "threshold": safety_settings[category]}
            for category in SAFETY_CATEGORIES if category in safety_settings
        ]
    return payload


class InteractionStream:
    """Accumulates Interactions SSE events into one chat-completion shaped result."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._status: str | None = None
        self._usage: dict[str, Any] | None = None
        self.terminal = False

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def feed(self, data: dict[str, Any]) -> None:
        kind = data.get("event_type")
        if kind == "step.start":
            step = data.get("step")
            if isinstance(step, dict) and step.get("type") == "model_output":
                for part in step.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        self._parts.append(part["text"])
        elif kind == "step.delta":
            delta = data.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "text" and isinstance(delta.get("text"), str):
                self._parts.append(delta["text"])
        elif kind == "interaction.completed":
            interaction = data.get("interaction")
            interaction = interaction if isinstance(interaction, dict) else {}
            self._status = interaction.get("status")
            usage = interaction.get("usage")
            self._usage = usage if isinstance(usage, dict) else None
            self.terminal = True
        elif kind == "error":
            error = data.get("error")
            message = str(error.get("message") if isinstance(error, dict) else "") or "The provider stream failed."
            raise ModelError("API_STREAM_INTERRUPTED", message, {"partial_output": bool(self._parts)})

    def result(self) -> dict[str, Any]:
        status = self._status or "completed"
        if status in {"failed", "cancelled"}:
            raise ModelError(
                "API_STREAM_INTERRUPTED",
                f"The provider ended the generation with status {status}.",
                {"partial_output": bool(self._parts)},
            )
        if status in {"requires_action", "requires_continuation"}:
            raise ModelError(
                "API_CONTINUATION_UNSUPPORTED",
                "The provider asked for a follow-up request, which Writer does not support yet.",
                {"status": status},
            )
        result: dict[str, Any] = {
            "choices": [{
                "message": {"content": self.text},
                "finish_reason": "length" if status == "incomplete" else "stop",
            }],
        }
        if self._usage is not None:
            result["usage"] = {
                "prompt_tokens": int(self._usage.get("total_input_tokens") or 0),
                "completion_tokens": int(self._usage.get("total_output_tokens") or 0)
                + int(self._usage.get("total_thought_tokens") or 0),
            }
        return result
