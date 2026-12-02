import unittest

from backend.models.contract import ModelError
from backend.models.gemini_interactions import (
    build_payload,
    messages_to_interaction,
    thinking_level_for,
)


class ThinkingLevelTests(unittest.TestCase):
    def test_levels_are_adjusted_to_what_the_model_supports(self):
        cases = [
            ("gemini-3.1-pro-preview", "minimal", "low"),
            ("gemini-3-pro-preview", "medium", "high"),
            ("gemini-3-pro-preview", "low", "low"),
            ("models/gemini-2.5-flash", "minimal", "low"),
            ("gemini-3-flash-preview", "minimal", "minimal"),
            ("gemini-3.6-flash", "minimal", "minimal"),  # models missing from the docs table pass through
        ]
        for model, requested, expected in cases:
            with self.subTest(model=model, requested=requested):
                self.assertEqual(thinking_level_for(model, requested), expected)


class MessageConversionTests(unittest.TestCase):
    def test_system_messages_join_and_names_are_dropped(self):
        system, steps = messages_to_interaction([
            {"role": "system", "name": "guide", "content": "A"},
            {"role": "system", "content": "B"},
            {"role": "user", "content": "brief"},
        ])
        self.assertEqual(system, "A\n\nB")
        self.assertEqual(steps, [{"type": "user_input", "content": [{"type": "text", "text": "brief"}]}])

    def test_assistant_turn_becomes_model_output(self):
        _, steps = messages_to_interaction([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "draft"},
            {"role": "user", "content": "fix"},
        ])
        self.assertEqual([step["type"] for step in steps], ["user_input", "model_output", "user_input"])
        self.assertEqual(steps[1]["content"], [{"type": "text", "text": "draft"}])

    def test_image_data_uri_becomes_base64_image_content(self):
        _, steps = messages_to_interaction([{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
        ]}])
        self.assertEqual(steps[0]["content"][1], {"type": "image", "data": "QUJD", "mime_type": "image/jpeg"})

    def test_non_data_or_malformed_image_urls_are_rejected(self):
        for url in ("https://example.com/a.png", "data:image/png,not-base64", "data:;base64,QUJD"):
            with self.subTest(url=url), self.assertRaises(ModelError) as caught:
                messages_to_interaction([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])
            self.assertEqual(caught.exception.code, "API_IMAGE_UNSUPPORTED")

    def test_no_system_message_returns_none(self):
        self.assertIsNone(messages_to_interaction([{"role": "user", "content": "x"}])[0])


class BuildPayloadTests(unittest.TestCase):
    def test_payload_shape_and_privacy_flags(self):
        payload = build_payload("models/gemini-3.6-flash", [
            {"role": "system", "content": "guide"},
            {"role": "user", "content": "x"},
        ], "medium")
        self.assertEqual(payload, {
            "model": "gemini-3.6-flash",
            "system_instruction": "guide",
            "input": [{"type": "user_input", "content": [{"type": "text", "text": "x"}]}],
            "stream": True,
            "store": False,
            "generation_config": {"thinking_level": "medium", "thinking_summaries": "none"},
        })

    def test_system_instruction_is_omitted_without_system_messages(self):
        self.assertNotIn("system_instruction", build_payload("m", [{"role": "user", "content": "x"}], "low"))


if __name__ == "__main__":
    unittest.main()
