"""Check condition balance, image deletion, stable retries, and independent previews."""
from collections import Counter
from io import BytesIO
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

from user_study.comparison_assignment import assign_comparisons, choose_comparisons, condition_key
from user_study.storage import ResponseStorageError


class ComparisonAssignmentTests(unittest.TestCase):
    def test_rpc_uses_server_only_call_and_validates_the_assignment(self):
        rid = "1" * 32
        result = {"response_id": rid, "group_id": "campus/campus_001", "main_id": "B0", "selected_ids": ["C1_A1", "C2_A1", "C3_A1"]}
        with patch.dict(os.environ, {
            "KNOW2SOCNAV_STORAGE_BACKEND": "supabase", "KNOW2SOCNAV_SUPABASE_URL": "https://example.supabase.co",
            "KNOW2SOCNAV_SUPABASE_SECRET_KEY": "test-only-key",
        }), patch("user_study.comparison_assignment.urlopen", return_value=BytesIO(json.dumps(result).encode())) as call:
            saved = assign_comparisons(rid, "campus/campus_001", "B0", result["selected_ids"])
            self.assertEqual(saved, result)
            self.assertTrue(call.call_args.args[0].full_url.endswith("/rpc/assign_questionnaire_comparisons"))

    def test_unconfirmed_rpc_never_falls_back_to_local_or_random(self):
        with patch.dict(os.environ, {
            "KNOW2SOCNAV_STORAGE_BACKEND": "supabase", "KNOW2SOCNAV_SUPABASE_URL": "https://example.supabase.co",
            "KNOW2SOCNAV_SUPABASE_SECRET_KEY": "test-only-key",
        }), patch("user_study.comparison_assignment.urlopen", side_effect=URLError("test-only failure")) as call:
            with self.assertRaises(ResponseStorageError):
                assign_comparisons("1" * 32, "campus/campus_001", "B0", ["C1_A1"])
            self.assertEqual(call.call_count, 2)

    def test_allocations_balance_conditions_and_alternatives(self):
        candidates = [f"C{c}_A{a}" for c in range(1, 7) for a in (1, 2)]
        history = []
        for number in range(120):
            selected = choose_comparisons(candidates, history, f"{number:032x}")
            self.assertEqual(len(selected), 3)
            self.assertEqual(len({condition_key(i) for i in selected}), 3)
            history.append({"selected_ids": selected})
        counts = Counter(condition_key(i) for r in history for i in r["selected_ids"])
        images = Counter(i for r in history for i in r["selected_ids"])
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertLessEqual(max(images.values()) - min(images.values()), 1)

    def test_retry_and_material_deletion_keep_surviving_targets(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "KNOW2SOCNAV_STORAGE_BACKEND": "local", "KNOW2SOCNAV_RESPONSE_DIR": root,
        }):
            pool = [f"C{i}_A1" for i in range(1, 7)]
            first = assign_comparisons("1" * 32, "hospital/hospital_031", "B0", pool)
            self.assertEqual(first, assign_comparisons("1" * 32, "hospital/hospital_031", "B0", pool))
            retired = first["selected_ids"][0]
            replacement = assign_comparisons("1" * 32, "hospital/hospital_031", "B0", [i for i in pool if i != retired])
            self.assertEqual(len(replacement["selected_ids"]), 3)
            self.assertNotIn(retired, replacement["selected_ids"])
            self.assertTrue(set(first["selected_ids"][1:]) <= set(replacement["selected_ids"]))
            short = assign_comparisons("2" * 32, "hospital/hospital_031", "B0", ["C1_A1", "C1_A2", "C2_A1"])
            self.assertEqual(len(short["selected_ids"]), 2)
            self.assertEqual(assign_comparisons("3" * 32, "hospital/hospital_031", "B0", [])["selected_ids"], [])

    def test_main_condition_is_not_its_own_comparison(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "KNOW2SOCNAV_STORAGE_BACKEND": "local", "KNOW2SOCNAV_RESPONSE_DIR": root,
        }):
            result = assign_comparisons("1" * 32, "campus/campus_001", "C1_A1", ["C1_A1", "C1_A2", "C2_A1", "task_3_1"])
            self.assertEqual(set(result["selected_ids"]), {"C2_A1", "task_3_1"})
