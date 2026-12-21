"""Retired entry rejection and group-scoped edit state, without storage writes."""
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
APP = Path(__file__).resolve().parents[1] / 'src/user_study/app.py'


class ReleaseEntryTests(unittest.TestCase):
    def setUp(self):
        patch('user_study.storage.save_progress', side_effect=AssertionError('No writes in entry tests')).start()
        patch('user_study.storage.save_response', side_effect=AssertionError('No writes in entry tests')).start()
        self.addCleanup(patch.stopall)

    def test_rejects_individual_cf_retired_group_and_old_replaced_main(self):
        for scene, image in [('campus_001', 'C1_A1'), ('campus_055', 'B0'), ('campus_008', 'B0')]:
            for designer in (False, True):
                app = AppTest.from_file(str(APP), default_timeout=30)
                app.query_params.update(scene=scene, image=image)
                if designer:
                    app.query_params['designer'] = '1'
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(any('link is not valid' in x.value for x in app.error))
                self.assertEqual(len(app.text_area), 0)

    def test_designer_group_change_starts_at_consent_and_does_not_reuse_edits(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params.update(scene='campus_001', image='B0', designer='1')
        app.run()
        app.sidebar.selectbox[1].select('5. Compare related images').run()
        app.session_state.comparison_assignments = {'comparisons:campus/campus_001:B0': {'selected_ids': ['task_99_99']}}
        app.run()
        self.assertEqual(app.session_state.answers['comparison_assignment']['selected_ids'], ['C1_A1', 'C1_A2', 'C3_A1'])
        first_key = app.text_area[0].key
        self.assertIn('campus/campus_001', first_key)
        app.text_area[0].set_value('ISOLATED EDIT MUST NOT LEAK').run()
        app.sidebar.selectbox[0].select('campus/campus_002/B0').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, 'Start here')
        app.sidebar.selectbox[1].select('5. Compare related images').run()
        self.assertFalse(app.exception)
        self.assertNotEqual(first_key, app.text_area[0].key)
        self.assertFalse(any('ISOLATED EDIT MUST NOT LEAK' in area.value for area in app.text_area))

    def test_participant_cannot_switch_group_mid_response(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params.update(scene='campus_001', image='B0')
        app.run()
        app.query_params['scene'] = 'campus_002'
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.active_group, 'campus/campus_001')
        self.assertTrue(any('original study link' in x.value for x in app.error))

if __name__ == '__main__':
    unittest.main()
