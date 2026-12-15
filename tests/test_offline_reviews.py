"""Keep image, claim, explanation, and original-knowledge references together."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from user_study.offline_reviews import MissingOfflineReview, canonical_sha, load_offline_reviews


class OfflineReviewTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        original = {"knowledge_id": "G1-K1", "text": "Leave space around moving people."}
        self.record = {
            "image": "campus/campus_001/B0.png", "image_sha256": "image-hash",
            "joint_batch_proposal": {"review_sha256": "review-hash"},
            "scene_proposal": {"fields": {"whole_scene": "Two people share a doorway."}},
            "knowledge_retrieval": {"knowledge_records": [original]},
        }
        source = {"image": self.record["image"], "image_sha256": "image-hash",
                  "review_sha256": "review-hash",
                  "joint_proposal_sha256": canonical_sha(self.record["joint_batch_proposal"]),
                  "scene_proposal_sha256": canonical_sha(self.record["scene_proposal"]),
                  "retrieval_sha256": canonical_sha(self.record["knowledge_retrieval"])}
        self.claims = {"status": "complete", "source": source,
            "knowledge_sources": [original], "cited_scene_fields": {"scene.whole_scene": "Two people share a doorway."},
            "answer": {"knowledge_items": [{"claim_id": f"K{i}", "text": "People use the doorway.",
                "field_ids": ["scene.whole_scene"], "knowledge_ids": ["G1-K1"]} for i in range(1, 7)]}}
        self.instructions = {"status": "complete", "source": {}, "answer": {
            "instructions": [{"instruction_id": f"I{i}", "type": ("motion", "communication", "coordination")[(i-1)%3],
                "instruction": "Allow the person to pass.", "why": "The doorway is shared.",
                "claim_ids": ["K1"], "explanation_claim_ids": ["K1"], "knowledge_ids": ["G1-K1"]}
                for i in range(1, 7)]}}

    def load(self):
        proposal = self.root / "B0.image_proposal.json"
        proposal.write_text(json.dumps(self.record))
        claims = self.root / "B0.knowledge_claims.json"
        claims.write_text(json.dumps(self.claims))
        self.instructions["source"] = {**self.claims["source"],
            "knowledge_claims_sha256": hashlib.sha256(claims.read_bytes()).hexdigest()}
        (self.root / "B0.knowledge_instructions.json").write_text(json.dumps(self.instructions))
        return load_offline_reviews("campus/campus_001", "B0", "image-hash", str(proposal))

    def test_reads_separate_files(self):
        claims, actions, _ = self.load()
        self.assertEqual(len(claims["answer"]["knowledge_items"]), 6)
        self.assertEqual(len(actions["answer"]["instructions"]), 6)

    def test_seven_claims_are_rejected(self):
        self.claims["answer"]["knowledge_items"].append(copy.deepcopy(self.claims["answer"]["knowledge_items"][0]))
        with self.assertRaisesRegex(MissingOfflineReview, "exactly six"):
            self.load()

    def test_explanation_must_link_to_its_action_claims(self):
        self.instructions["answer"]["instructions"][0]["explanation_claim_ids"] = ["K2"]
        with self.assertRaisesRegex(MissingOfflineReview, "claim links"):
            self.load()

    def test_changed_original_knowledge_is_rejected(self):
        self.claims["knowledge_sources"][0] = {"knowledge_id": "G1-K1", "text": "Different original text"}
        with self.assertRaisesRegex(MissingOfflineReview, "original knowledge"):
            self.load()

    def test_all_three_instruction_types_are_required(self):
        for action in self.instructions["answer"]["instructions"]:
            action["type"] = "motion"
        with self.assertRaisesRegex(MissingOfflineReview, "all three types"):
            self.load()
