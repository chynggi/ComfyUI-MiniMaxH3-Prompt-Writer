import sys
import unittest
from unittest.mock import patch

from backend.models.api_clients import build_gemini_client, build_openai_client, split_gemini_base_url
from backend.models.contract import ModelError


class SplitGeminiBaseUrlTests(unittest.TestCase):
    def test_last_path_segment_is_the_api_version(self):
        self.assertEqual(
            split_gemini_base_url("https://generativelanguage.googleapis.com/v1beta"),
            ("https://generativelanguage.googleapis.com", "v1beta"),
        )
        self.assertEqual(
            split_gemini_base_url("http://127.0.0.1:5000/gemini/v1/"),
            ("http://127.0.0.1:5000/gemini", "v1"),
        )


class ClientFactoryTests(unittest.TestCase):
    def test_openai_client_never_retries_and_always_has_a_key(self):
        client = build_openai_client("http://127.0.0.1:1/v1", "", user_agent="H3/test", timeout=3)
        try:
            self.assertEqual(client.max_retries, 0)
            self.assertTrue(client.api_key)
            self.assertEqual(client.default_headers["User-Agent"], "H3/test")
        finally:
            client.close()

    def test_missing_sdk_reports_an_install_hint(self):
        for builder, args, module in (
            (build_openai_client, ("http://x/v1", "k"), "openai"),
            (build_gemini_client, ("http://x/v1beta", "k"), "google"),
        ):
            with self.subTest(module=module), patch.dict(sys.modules, {module: None}):
                with self.assertRaises(ModelError) as caught:
                    builder(*args, user_agent="ua", timeout=1, **({"api_revision": "r"} if module == "google" else {}))
                self.assertEqual(caught.exception.code, "API_SDK_MISSING")
                self.assertIn("requirements.txt", caught.exception.message)


if __name__ == "__main__":
    unittest.main()
