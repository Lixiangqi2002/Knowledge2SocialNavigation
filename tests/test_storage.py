"""Submission storage must confirm a write before reporting success."""

from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

from user_study.storage import ResponseStorageError, save_response


PAYLOAD = {"participant_id": "test-1", "image_id": "B0", "answers": {"a": 1}}


class _Response(BytesIO):
    status = 201


class StorageTests(unittest.TestCase):
    def test_local_response_contains_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"KNOW2SOCNAV_STORAGE_BACKEND": "local", "KNOW2SOCNAV_RESPONSE_DIR": directory},
        ):
            stored = save_response(PAYLOAD, response_id="receipt-1")
            self.assertEqual(stored.local_path, Path(directory) / "receipt-1.json")
            self.assertEqual(json.loads(stored.json_text)["response_id"], "receipt-1")
            self.assertEqual(json.loads(stored.local_path.read_text())["answers"], {"a": 1})

    def test_supabase_requires_confirmed_matching_row(self) -> None:
        with patch.dict(
            os.environ,
            {
                "KNOW2SOCNAV_STORAGE_BACKEND": "supabase",
                "KNOW2SOCNAV_SUPABASE_URL": "https://example.supabase.co",
                "KNOW2SOCNAV_SUPABASE_SECRET_KEY": "private-test-key",
            },
        ), patch("user_study.storage.urlopen") as post:
            post.return_value.__enter__.return_value = _Response(
                b'[{"response_id":"receipt-2"}]'
            )
            stored = save_response(PAYLOAD, response_id="receipt-2")
            self.assertEqual(stored.backend, "supabase")
            self.assertIsNone(stored.local_path)
            request = post.call_args.args[0]
            self.assertEqual(json.loads(request.data)["payload"]["image_id"], "B0")
            self.assertEqual(request.get_header("Apikey"), "private-test-key")
            self.assertIsNone(request.get_header("Authorization"))
            self.assertNotIn("on_conflict", request.full_url)
            self.assertEqual(request.get_header("Prefer"), "return=representation")

    def test_failed_remote_write_does_not_claim_success(self) -> None:
        with patch.dict(
            os.environ,
            {
                "KNOW2SOCNAV_STORAGE_BACKEND": "supabase",
                "KNOW2SOCNAV_SUPABASE_URL": "https://example.supabase.co",
                "KNOW2SOCNAV_SUPABASE_SECRET_KEY": "private-test-key",
            },
        ), patch("user_study.storage.urlopen", side_effect=URLError("offline")):
            with self.assertRaises(ResponseStorageError):
                save_response(PAYLOAD, response_id="receipt-3")


if __name__ == "__main__":
    unittest.main()
