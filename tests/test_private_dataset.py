from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from user_study.private_dataset import PrivateImageDataset, image_keys_from_folder
from user_study.dataset_study import reviewed_people, proposal_records


class PrivateDatasetTests(unittest.TestCase):
    def test_folder_menu_uses_only_manifest_main_images(self):
        from user_study.maintained_catalog import DATA_ROOT
        from user_study.release_catalog import read_catalog, entry_keys
        keys = image_keys_from_folder(DATA_ROOT)
        self.assertEqual(len(keys), 218)
        self.assertEqual(keys, entry_keys(read_catalog(DATA_ROOT / "manifest.json")))
        self.assertIn(("hospital/hospital_162_B", "C3_A1"), keys)
        self.assertNotIn(("campus/campus_001", "C1_A1"), keys)

    def test_rejects_bad_image_path_before_network(self):
        dataset = PrivateImageDataset("dummy")
        with self.assertRaises(ValueError):
            dataset.file("campus/campus_001", "../secret", ".png")
        with self.assertRaises(ValueError):
            dataset.file("campus/campus_001", "../secret", "_person_review.json")

    def test_reviewed_ids_follow_curated_mapping(self):
        review = {"reviewed_id_to_source_id": {"P#1": "P2", "P#2": "P5"}}
        boxes = {"detections": [{"id": "P1"}, {"id": "P2"}, {"id": "P5"}]}
        self.assertEqual(reviewed_people(review, boxes), [("P#1", "P2"), ("P#2", "P5")])

    def test_missing_proposal_items_remain_empty(self):
        self.assertEqual(proposal_records(None, "cards"), [])


if __name__ == "__main__":
    unittest.main()
