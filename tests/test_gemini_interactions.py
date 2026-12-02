import unittest

from backend.models.contract import ModelError
from backend.models.gemini_interactions import (
    InteractionStream,
    build_payload,
    messages_to_interaction,
    normalize_safety_settings,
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
            # dated snapshots and suffixed variants follow their base model; the longest base wins
            ("gemini-2.5-flash-preview-09-2025", "minimal", "low"),
            ("gemini-2.5-flash-lite-preview-09-2025", "minimal", "low"),
            ("gemini-3.1-pro-preview-customtools", "minimal", "low"),
            ("gemini-3-pro-preview-foo", "medium", "high"),
            ("gemini-2.5-flashy", "minimal", "minimal"),  # not a variant of gemini-2.5-flash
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


class SafetySettingsTests(unittest.TestCase):
    def test_normalize_drops_off_and_keeps_documented_category_order(self):
        self.assertEqual(
            normalize_safety_settings({
                "jailbreak": "block_low_and_above",
                "hate_speech": "off",
                "harassment": "block_only_high",
                "dangerous_content": "block_medium_and_above",
                "sexually_explicit": "block_low_and_above",
            }),
            {
                "harassment": "block_only_high",
                "sexually_explicit": "block_low_and_above",
                "dangerous_content": "block_medium_and_above",
                "jailbreak": "block_low_and_above",
            },
        )
        self.assertEqual(list(normalize_safety_settings({"jailbreak": "block_only_high", "harassment": "block_only_high"})),
                         ["harassment", "jailbreak"])

    def test_normalize_treats_missing_settings_as_provider_default(self):
        self.assertEqual(normalize_safety_settings(None), {})
        self.assertEqual(normalize_safety_settings({}), {})

    def test_normalize_rejects_unknown_categories_and_thresholds(self):
        for invalid in ({"violence": "off"}, {"harassment": "block_none"}, {"harassment": 2},
                        {"harassment": True}, ["harassment"], "off"):
            with self.subTest(invalid=invalid), self.assertRaises(ModelError) as caught:
                normalize_safety_settings(invalid)
            self.assertEqual(caught.exception.code, "API_SAFETY_SETTING_INVALID")

    def test_payload_lists_safety_settings_only_when_set(self):
        messages = [{"role": "user", "content": "x"}]
        payload = build_payload("m", messages, "low", {"hate_speech": "block_low_and_above", "harassment": "block_only_high"})
        self.assertEqual(payload["safety_settings"], [
            {"type": "harassment", "threshold": "block_only_high"},
            {"type": "hate_speech", "threshold": "block_low_and_above"},
        ])
        self.assertNotIn("safety_settings", build_payload("m", messages, "low"))
        self.assertNotIn("safety_settings", build_payload("m", messages, "low", {}))


def _events(*, last_status="completed"):
    return [
        {"event_type": "interaction.created", "interaction": {"id": "i1", "status": "in_progress"}},
        {"event_type": "step.start", "index": 0, "step": {"type": "thought", "signature": "s", "summary": []}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "thought_signature", "signature": "zzz"}},
        {"event_type": "step.stop", "index": 0},
        {"event_type": "step.start", "index": 1,
         "step": {"type": "model_output", "content": [{"type": "text", "text": "Once upon"}]}},
        {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": " a time"}},
        {"event_type": "step.stop", "index": 1},
        {"event_type": "interaction.completed", "interaction": {"id": "i1", "status": last_status, "usage": {
            "total_input_tokens": 10, "total_output_tokens": 5, "total_thought_tokens": 3, "total_tokens": 18}}},
    ]


class InteractionStreamTests(unittest.TestCase):
    @staticmethod
    def _run(events):
        stream = InteractionStream()
        for event in events:
            stream.feed(event)
        return stream

    def test_text_in_step_start_and_delta_is_concatenated_and_thoughts_ignored(self):
        stream = self._run(_events())
        self.assertEqual(stream.text, "Once upon a time")
        self.assertTrue(stream.terminal)
        result = stream.result()
        self.assertEqual(result["choices"][0], {"message": {"content": "Once upon a time"}, "finish_reason": "stop"})
        self.assertEqual(result["usage"], {"prompt_tokens": 10, "completion_tokens": 8})

    def test_incomplete_maps_to_length(self):
        stream = self._run(_events(last_status="incomplete"))
        self.assertEqual(stream.result()["choices"][0]["finish_reason"], "length")

    def test_failed_and_continuation_statuses_raise(self):
        for status, code in (
            ("failed", "API_STREAM_INTERRUPTED"),
            ("cancelled", "API_STREAM_INTERRUPTED"),
            ("requires_continuation", "API_CONTINUATION_UNSUPPORTED"),
            ("requires_action", "API_CONTINUATION_UNSUPPORTED"),
        ):
            with self.subTest(status=status), self.assertRaises(ModelError) as caught:
                self._run(_events(last_status=status)).result()
            self.assertEqual(caught.exception.code, code)

    def test_error_event_raises_with_partial_flag(self):
        stream = InteractionStream()
        stream.feed(_events()[4])
        with self.assertRaises(ModelError) as caught:
            stream.feed({"event_type": "error", "error": {"code": "x", "message": "upstream stopped"}})
        self.assertEqual(caught.exception.code, "API_STREAM_INTERRUPTED")
        self.assertTrue(caught.exception.details["partial_output"])

    def test_missing_completed_event_is_not_terminal(self):
        self.assertFalse(self._run(_events()[:-1]).terminal)

    def test_thought_only_stream_yields_empty_text(self):
        events = [event for event in _events() if event.get("index") != 1]
        self.assertEqual(self._run(events).text, "")

    def test_usage_is_omitted_when_the_provider_reports_none(self):
        events = _events()
        events[-1] = {"event_type": "interaction.completed", "interaction": {"id": "i1", "status": "completed"}}
        self.assertNotIn("usage", self._run(events).result())


if __name__ == "__main__":
    unittest.main()
