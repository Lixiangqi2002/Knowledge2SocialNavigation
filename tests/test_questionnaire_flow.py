"""Exercise navigation and irreversible eligibility outcomes without saving responses."""
from pathlib import Path
import unittest
from unittest.mock import patch
import json

from streamlit.testing.v1 import AppTest
from user_study.storage import StoredResponse

APP = Path(__file__).resolve().parents[1] / "src/user_study/app.py"


class QuestionnaireFlowTests(unittest.TestCase):
    def app(self, designer=False):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params.update({"scene": "campus_001", "image": "C1_A2"})
        if designer:
            app.query_params["designer"] = "1"
        app.run()
        self.assertEqual(list(app.exception), [])
        return app

    def test_designer_can_open_all_pages_without_answering(self):
        app = self.app(True)
        for page in ["0. Information sheet and consent", "1. Review", "2. User Answer",
                     "3. Space and robot action", "4. Review claims", "5. Instruction review",
                     "6. Compare related images"]:
            app.sidebar.selectbox[1].select(page).run()
            self.assertEqual(list(app.exception), [], page)
            self.assertEqual(list(app.error), [], page)
            if not page.startswith("0."):
                self.assertTrue(any(s.value.startswith(page[:2]) for s in app.subheader), page)
        self.assertTrue(any("counterfactual robot task" in m.value for m in app.markdown))

    def test_no_consent_moves_to_exit_page(self):
        app = self.app()
        self.assertEqual(len(app.radio), 1)
        app.radio[0].set_value("No").run()
        app.button(key="confirm_consent").click().run()
        self.assertEqual(app.query_params["exit"], "no_consent")
        self.assertEqual(len(app.radio), 0)
        app.run()
        self.assertEqual(len(app.radio), 0)
        self.assertEqual(list(app.exception), [])

    def test_consent_is_locked_before_attitude_appears(self):
        app = self.app()
        app.radio[0].set_value("Yes").run()
        app.button(key="confirm_consent").click().run()
        self.assertTrue(app.radio[0].disabled)
        self.assertEqual(app.radio[0].value, "Yes")
        self.assertEqual(len(app.radio), 2)
        app.radio[1].set_value(app.radio[1].options[-1]).run()
        next(b for b in app.button if b.label == "Continue to questionnaire").click().run()
        self.assertEqual(app.query_params["exit"], "screened_out")
        self.assertEqual(len(app.radio), 0)

    def enter_body(self):
        app = self.app()
        app.radio[0].set_value("Yes").run()
        app.button(key="confirm_consent").click().run()
        app.radio[1].set_value("Somewhat positive").run()
        next(b for b in app.button if b.label == "Continue to questionnaire").click().run()
        return app

    def through_combinations(self, app):
        app.get("button_group")[0].set_value(4).run()
        next(b for b in app.button if b.label == "Confirm scene and people").click().run()
        for _ in range(10):
            groups = [g for g in app.get("button_group") if
                      g.label == "Do these details and keywords suggest a social norm or social information?"]
            if not groups:
                break
            groups[0].set_value("No").run()
            next(b for b in app.button if b.label == "Save and next").click().run()
        app.radio[0].set_value("No").run()

    def test_participant_required_answers_and_complete_submission(self):
        stored = StoredResponse("test-receipt", '{"response_id":"test-receipt"}', "supabase")
        with patch("user_study.storage.storage_backend", return_value="supabase"), \
             patch("user_study.storage.storage_is_ready", return_value=True), \
             patch("user_study.storage.save_response", return_value=stored) as save:
            app = self.enter_body()
            next(b for b in app.button if b.label == "Confirm scene and people").click().run()
            self.assertTrue(app.warning)
            self.assertEqual(app.session_state.questionnaire_stage, 0)
            self.through_combinations(app)
            next(b for b in app.button if b.label == "Save and continue").click().run()
            next(r for r in app.radio if r.label == "Attention check: Please select No.").set_value("No").run()
            next(b for b in app.button if b.label == "Save and continue").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 2)
            next(b for b in app.button if b.label == "Save space ratings").click().run()
            next(b for b in app.button if b.label == "Save your instruction").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 2)
            app.text_area[0].set_value("Wait for the doorway to clear.")
            app.text_area[1].set_value("A person is still passing through the doorway.")
            app.multiselect[0].set_value(["__none_of_them_above__"])
            app.radio[0].set_value("No")
            app.radio[1].set_value("No")
            next(b for b in app.button if b.label == "Save your instruction").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 4)
            next(b for b in app.button if b.label == "Save and continue").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 4)
            for group in app.get("button_group"):
                group.set_value(4)
            next(b for b in app.button if b.label == "Save and continue").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 7)
            for group in app.get("button_group"):
                group.set_value(4)
            for select in app.multiselect:
                select.set_value(["Claim 1"])
            next(b for b in app.button if b.label == "Save my review").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 8)
            next(b for b in app.button if b.label.startswith("Save and ")).click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 8)
            for _ in range(10):
                if app.session_state.questionnaire_stage != 8:
                    break
                for field in app.text_input:
                    field.set_value("No change is needed.")
                next(b for b in app.button if b.label.startswith("Save and ")).click().run()
                self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state.questionnaire_stage, 9)
            save.assert_called_once()
            payload = save.call_args.args[0]
            self.assertEqual(len(payload["prepared_materials"]["claims"]["knowledge_items"]), 6)
            self.assertEqual(len(payload["prepared_materials"]["instructions"]["instructions"]), 6)
            self.assertTrue(payload["answers"]["counterfactual_scene_reviews"])
            self.assertTrue(app.success)

    def test_failed_attention_check_moves_to_exit_page(self):
        with patch("user_study.storage.storage_backend", return_value="supabase"), \
             patch("user_study.storage.storage_is_ready", return_value=True):
            app = self.enter_body()
            self.through_combinations(app)
            next(r for r in app.radio if r.label == "Attention check: Please select No.").set_value("Yes").run()
            next(b for b in app.button if b.label == "Save and continue").click().run()
            self.assertEqual(app.query_params["exit"], "attention_failed")
            self.assertEqual(len(app.radio), 0)
            app.run()
            self.assertEqual(len(app.radio), 0)
