"""Release boundary, hash provenance, independent claim links and edit metrics."""
from pathlib import Path
import json
import tempfile
import unittest

from user_study.maintained_catalog import DATA_ROOT
from user_study.release_catalog import read_catalog, asset_paths
from user_study.offline_reviews import load_offline_reviews, MissingOfflineReview
from user_study.comparison_text import edited_description, description_from_scene
from user_study.dataset_study import build_dataset_study


class ReleaseContractTests(unittest.TestCase):
    def test_exact_release_and_manual_order(self):
        release = read_catalog(DATA_ROOT / 'manifest.json')
        groups = {g['group_id']: g for g in release['groups']}
        self.assertEqual(len(asset_paths(release)), 9656)
        self.assertEqual(groups['hospital/hospital_162_B']['baseline_source_id'], 'C3_A1')
        self.assertEqual([x['id'] for x in groups['campus/campus_060']['counterfactuals']], ['C2_A1', 'C1_A1'])
        self.assertEqual(groups['campus/campus_006']['counterfactuals'][2]['id'], 'task_4_1')
        self.assertNotIn('campus/campus_055', groups)

    def test_empty_support_is_valid_even_when_knowledge_overlaps(self):
        gid, stem = 'campus/campus_001', 'B0'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for suffix in ('.image_proposal.json', '.knowledge_claims.json', '.knowledge_instructions.json', '_person_review.json'):
                (root / (stem + suffix)).write_bytes((DATA_ROOT / gid / (stem + suffix)).read_bytes())
            action_path = root / (stem + '.knowledge_instructions.json')
            actions = json.loads(action_path.read_text())
            actions['answer']['instructions'][0]['supporting_claim_ids'] = []
            actions['answer']['instructions'][0]['conflicting_claim_ids'] = ['K1']
            action_path.write_text(json.dumps(actions))
            pp = root / (stem + '.image_proposal.json')
            sha = json.loads(pp.read_text())['image_sha256']
            _, actual, _ = load_offline_reviews(gid, stem, sha, str(pp))
            first = actual['answer']['instructions'][0]
            self.assertEqual(first['supporting_claim_ids'], [])
            self.assertEqual(first['conflicting_claim_ids'], ['K1'])
            actions['answer']['instructions'][0]['conflicting_claim_ids'] = ['K99']
            action_path.write_text(json.dumps(actions))
            with self.assertRaises(MissingOfflineReview):
                load_offline_reviews(gid, stem, sha, str(pp))
            # Even harmless whitespace in the proposal invalidates its raw-file hash.
            pp.write_bytes(pp.read_bytes() + b'\n')
            with self.assertRaises(MissingOfflineReview):
                load_offline_reviews(gid, stem, sha, str(pp))

    def test_task_only_uses_main_pp_and_keeps_tasks_separate(self):
        release = read_catalog(DATA_ROOT / 'manifest.json')
        entry = next(g for g in release['groups'] if g['group_id'] == 'campus/campus_006')
        gid = entry['group_id']
        ids = [entry['baseline_source_id']] + [x['id'] for x in entry['counterfactuals'] if x['type'] == 'image']
        study = build_dataset_study(gid, ids, lambda stem, suffix: DATA_ROOT / gid / (stem + suffix), entry)
        original, task = study['scenes']['B0'], study['scenes']['task_4_1']
        self.assertNotEqual(original['robot_task'], task['robot_task'])
        self.assertEqual(description_from_scene(original), description_from_scene(task))
        paragraph = description_from_scene(task)
        self.assertLessEqual(len(paragraph['text'].split()), 125)
        self.assertTrue(set(paragraph['source_field_ids']) <= paragraph['source_fields'].keys())
        same = edited_description(paragraph, paragraph['text'])
        self.assertFalse(same['changed'])
        self.assertEqual(same['modification_ratio'], 0)
        blank = edited_description(paragraph, '')
        self.assertTrue(blank['changed'])
        self.assertEqual(blank['modification_ratio'], 1)

if __name__ == '__main__':
    unittest.main()
