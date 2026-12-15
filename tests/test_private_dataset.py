from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from user_study.private_dataset import PrivateImageDataset, image_keys_from_folder
from user_study.dataset_questionnaire import reviewed_people, proposal_records


class PrivateDatasetTests(unittest.TestCase):
    def test_folder_menu_uses_only_primary_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            group = root / "campus" / "campus_001"
            group.mkdir(parents=True)
            for name in ("B0.png", "C1_A1.png", "B0_depth.png", "B0.image_proposal.json"):
                (group / name).touch()
            self.assertEqual(
                image_keys_from_folder(root),
                (("campus/campus_001", "B0"), ("campus/campus_001", "C1_A1")),
            )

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
