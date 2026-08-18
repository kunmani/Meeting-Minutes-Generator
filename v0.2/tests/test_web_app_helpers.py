"""web_app 헬퍼(업로드 파일명, 설정 키 마스킹, Ollama 호스트 허용) 단위 테스트."""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import web_app


class SafeUploadFilenameTest(unittest.TestCase):
    def test_accepts_wav_and_strips_path(self):
        name = web_app._safe_upload_filename(r"..\..\secret\회의.wav")
        self.assertTrue(name.endswith(".wav"))
        self.assertNotIn("..", name)
        self.assertNotIn("\\", name)
        self.assertNotIn("/", name)

    def test_rejects_disallowed_extension(self):
        self.assertIsNone(web_app._safe_upload_filename("note.exe"))
        self.assertIsNone(web_app._safe_upload_filename("a.pptx"))


class PublicConfigMaskingTest(unittest.TestCase):
    def test_masks_key_and_flags_presence(self):
        public = web_app._public_config({"exaone_api_key": "sk-secret-value", "ollama_host": "http://localhost:11434"})
        self.assertEqual(public["exaone_api_key"], web_app.MASKED_API_KEY)
        self.assertTrue(public["exaone_api_key_set"])
        self.assertNotIn("sk-secret-value", public["exaone_api_key"])

    def test_empty_key_is_not_masked(self):
        public = web_app._public_config({"exaone_api_key": ""})
        self.assertEqual(public["exaone_api_key"], "")
        self.assertFalse(public["exaone_api_key_set"])

    def test_defaults_capture_toggles_on(self):
        public = web_app._public_config({})
        self.assertTrue(public["mic_enabled"])
        self.assertTrue(public["speaker_enabled"])


class AsBoolTest(unittest.TestCase):
    def test_bool_strings(self):
        self.assertTrue(web_app._as_bool("true"))
        self.assertFalse(web_app._as_bool("false", True))
        self.assertTrue(web_app._as_bool(None, True))
        self.assertFalse(web_app._as_bool(None, False))


class OllamaHostAllowlistTest(unittest.TestCase):
    def test_localhost_allowed(self):
        self.assertTrue(web_app._is_allowed_ollama_host("http://localhost:11434"))
        self.assertTrue(web_app._is_allowed_ollama_host("http://127.0.0.1:11434"))

    def test_arbitrary_remote_rejected(self):
        with mock.patch.object(web_app, "_load_config", return_value={}):
            self.assertFalse(web_app._is_allowed_ollama_host("http://evil.example:11434"))


if __name__ == "__main__":
    unittest.main()
