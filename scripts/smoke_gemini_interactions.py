# /// script
# requires-python = ">=3.10"
# dependencies = ["av>=12,<17", "Pillow>=10,<13", "numpy>=1.26,<3", "openai>=1.40,<4", "google-genai>=2.3.0,<4"]
# ///
"""Manual live smoke test for the Gemini Interactions transport.

Usage (PowerShell): $env:GEMINI_API_KEY = "<key>"; uv run scripts/smoke_gemini_interactions.py [--model gemini-3.6-flash]

Outside ComfyUI the backend's `folder_paths` import is satisfied by the CI stub.
Prints PASS/FAIL per check only; the key and prompts are never printed.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tests" / "ci_stubs"))  # appended: a real ComfyUI folder_paths wins

from backend.models.api_provider_backend import PRESETS, ApiConnection, ApiProviderBackend  # noqa: E402
from backend.models.contract import ModelError  # noqa: E402
from backend.models.gemini_interactions import THINKING_LEVELS, build_payload  # noqa: E402

PNG_1X1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
STORY = [{"role": "user", "content": "Write a 300 word story about a lighthouse."}]


def check(name: str, run) -> bool:
    try:
        detail = run()
    except ModelError as error:
        print(f"FAIL  {name}: {error.code}")
        return False
    except AssertionError as error:
        print(f"FAIL  {name}: {error}")
        return False
    print(f"PASS  {name}" + (f" ({detail})" if detail else ""))
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3.6-flash")
    model = parser.parse_args().model
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("Set GEMINI_API_KEY first.")
        return 2
    backend = ApiProviderBackend()
    connection = ApiConnection(
        id="smoke", preset="gemini", base_url=PRESETS["gemini"]["base_url"], api_key=key,
        custom_images=False, custom_context_tokens=None, reasoning_effort="low",
    )

    def call(messages, level="low", **generation_config):
        payload = build_payload(model, messages, level)
        payload["generation_config"].update(generation_config)
        return backend._request_interaction_stream(connection, payload)

    def list_models():
        models = backend._fetch_models(connection)
        assert any(m["remote_model"] == model for m in models), f"{model} missing from {len(models)} listed models"
        return f"{len(models)} models"

    def text():
        result = call([{"role": "user", "content": "Reply with the single word OK."}])
        assert result["choices"][0]["message"]["content"].strip(), "empty text"
        return f"finish={result['choices'][0]['finish_reason']}, usage={result.get('usage')}"

    def image():
        call([{"role": "user", "content": [
            {"type": "text", "text": "Describe this image in five words."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_1X1}"}}]}])

    def truncated():
        reason = call(STORY, max_output_tokens=16)["choices"][0]["finish_reason"]
        assert reason == "length", f"finish_reason={reason}"

    def history():
        call([{"role": "user", "content": "Draft one sentence."},
              {"role": "assistant", "content": "The lighthouse stood alone."},
              {"role": "user", "content": "Make it longer."}])

    results = [
        check("model list", list_models),
        check("text stream", text),
        check("image input", image),
        check("max_output_tokens -> length", truncated),
        check("user/model_output/user history", history),
    ]
    for level in THINKING_LEVELS:  # informational: records which levels the model accepts
        check(f"thinking_level={level} (info)", lambda level=level: call(STORY[:1], level=level) and None)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
