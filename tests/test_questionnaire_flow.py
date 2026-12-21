"""Exercise navigation and irreversible eligibility outcomes without saving responses."""
from pathlib import Path
import unittest
from unittest.mock import patch
import json
import hashlib

from streamlit.testing.v1 import AppTest
from user_study.storage import ResponseStorageError, StoredResponse

APP = Path(__file__).resolve().parents[1] / "src/user_study/app.py"


class QuestionnaireFlowTests(unittest.TestCase):
    def setUp(self):
        # UI tests never create real participant tables or write research answers.
        self.progress = patch("user_study.storage.save_progress", return_value=StoredResponse("preview", "{}", "supabase")).start()
        patch("user_study.storage.storage_backend", return_value="supabase").start()
        patch("user_study.storage.storage_is_ready", return_value=True).start()
        patch("user_study.comparison_assignment.assign_comparisons", side_effect=AssertionError("Manifest comparisons must never be allocated")).start()
        self.addCleanup(patch.stopall)

    def app(self, designer=False, pid=None):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params.update({"scene": "campus_001", "image": "B0"})
        if designer:
            app.query_params["designer"] = "1"
        if pid:
            app.query_params.update({"PROLIFIC_PID": pid, "STUDY_ID": "do-not-save-study", "SESSION_ID": "do-not-save-session"})
        app.run()
        self.assertEqual(list(app.exception), [])
        return app

    def test_prolific_pid_is_captured_at_consent_and_cannot_change_with_the_url(self):
        pid = "abcdef0123456789abcdef01"
        app = self.app(pid=pid)
        self.progress.assert_not_called()
        text = "\n".join(m.value for m in app.markdown)
        self.assertIn("Your Prolific ID is a code assigned by Prolific.", text)
        self.assertNotIn("response record does not save a Prolific ID", text)
        app.radio[0].set_value("Yes").run()
        app.button(key="confirm_consent").click().run()
        record = self.progress.call_args.args[0]
        self.assertEqual(record["prolific_pid"], pid)
        self.assertTrue(record["consent"]["prolific_id_recording_disclosed"])
        self.assertNotIn("STUDY_ID", record)
        self.assertNotIn("SESSION_ID", record)
        app.query_params["PROLIFIC_PID"] = "abcdef0123456789abcdef02"
        app.radio[0].set_value("Somewhat positive").run()
        app.button(key="submit_robot_attitude").click().run()
        self.assertEqual(self.progress.call_args.args[0]["prolific_pid"], pid)

    def test_page_zero_has_only_a_collapsed_full_sheet_and_11_consents(self):
        app = self.app()
        self.assertEqual(len(app.get("download_button")), 0)
        full_sheet = next(e for e in app.expander if e.label == "Read the full information sheet")
        self.assertFalse(full_sheet.proto.expanded)
        self.assertIn("Submitted page answers are saved", "\n".join(m.value for m in app.markdown))
        app.radio[0].set_value("Yes").run()
        app.button(key="confirm_consent").click().run()
        record = self.progress.call_args.args[0]
        self.assertEqual(len(record["consent"]["statements"]), 11)
        self.assertEqual(record["consent"]["information_summary_version"], "short-overview-2026-12-16-v4")
        self.assertEqual(record["consent"]["privacy_notice_version"], "prolific-pid-24-hour-withdrawal-2026-12-16")
        self.assertTrue(any("within 24 hours of final submission" in s for s in record["consent"]["statements"]))
        self.assertNotEqual(record["consent"]["information_full_sha256"], record["consent"]["information_display_sha256"])
        self.assertNotIn("information_pdf_sha256", record["consent"])
        self.assertFalse(any(r.label == "Do you agree to take part in this study?" for r in app.radio))

    def test_designer_can_open_all_pages_without_answering(self):
        app = self.app(True)
        for page in ["Information sheet and consent", "1. Review", "2. User Answer",
                     "3. Space and robot action", "4. Claims and instructions",
                     "5. Compare related images"]:
            app.sidebar.selectbox[1].select(page).run()
            self.assertEqual(list(app.exception), [], page)
            self.assertEqual(list(app.error), [], page)
            if page != "Information sheet and consent":
                self.assertTrue(any(s.value.startswith(page[:2]) for s in app.subheader), page)
        self.assertTrue(any(m.value.startswith("### Review ") for m in app.markdown))

    def test_page_one_cannot_skip_people_and_next_person_selects_next_tab(self):
        app = self.enter_body()
        self.assertFalse(any(b.label == "Save and continue" for b in app.button))
        app.button(key="next_person_B0_P#1").click().run()
        self.assertEqual(app.session_state["compact_people_review_tabs_B0"], "P#1")
        self.assertTrue(any("overall score for P#1" in w.value for w in app.warning))
        app.session_state["compact_people_review_tabs_B0_v0"] = "P#3"
        app.run()
        self.assertFalse(any(b.label == "Save and continue" for b in app.button))
        self.assertTrue(any("every earlier person" in x.value for x in app.info))
        app.session_state["compact_people_review_tabs_B0"] = "P#1"
        app.session_state["compact_people_review_tabs_B0_v0"] = "P#1"
        app.run()
        app.get("button_group")[0].set_value(4).run()
        app.button(key="next_person_B0_P#1").click().run()
        self.assertEqual(app.session_state["compact_people_review_tabs_B0"], "P#2")
        self.assertEqual(app.session_state.answers["reviewed_person_ids"], ["P#1"])
        self.assertFalse(any(b.label == "Save and continue" for b in app.button))
        next(g for g in app.get("button_group") if g.key == "compact_B0_P#2_quality_rating").set_value(4).run()
        app.button(key="next_person_B0_P#2").click().run()
        self.assertEqual(app.session_state["compact_people_review_tabs_B0"], "P#3")
        self.assertTrue(any(b.label == "Save and continue" for b in app.button))
        self.assertEqual(app.session_state.questionnaire_stage, 0)
        self.assertEqual(app.session_state.answers["person_review_steps"]["P#1"]["overall_quality_rating"], 4)
        app.button(key="finish_people_B0").click().run()
        self.assertEqual(app.session_state.questionnaire_stage, 0)
        self.assertTrue(any("overall score for every person" in w.value for w in app.warning))
        self.assertFalse(any(m.label == "Which parts need the most improvement?" for m in app.multiselect))

    def test_page_two_shows_all_sets_and_missing_without_paging_or_duplicate_summary(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("2. User Answer").run()
        text = "\n".join(m.value for m in app.markdown)
        self.assertIn("Scene ·", text)
        count = len(app.session_state["retrieval_plan_B0"]["groups"])
        self.assertEqual(len(app.get("button_group")), count)
        self.assertTrue(any(r.label == "Is there anything else you want to add?" for r in app.radio))
        self.assertFalse(any(b.label == "Save and next" for b in app.button))
        app.get("button_group")[0].set_value("Yes").run()
        app.text_area[0].set_value("Let people finish passing through the doorway.").run()
        app.get("button_group")[1].set_value("No").run()
        text = "\n".join(m.value for m in app.markdown)
        self.assertNotIn("Your saved answers from this page", text)
        self.assertEqual(app.text_area[0].value, "Let people finish passing through the doorway.")
        self.assertNotIn("combination", text.lower())
        self.assertEqual(len(app.get("button_group")), count)
        self.assertEqual(len(app.text_area), 1)
        self.assertEqual(len(app.text_input), 0)

    def test_page_three_has_no_explanations_and_has_a_25_word_limit(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("3. Space and robot action").run()
        self.assertEqual(len(app.text_area), 1)
        app.radio[0].set_value("Yes").run()
        app.radio[1].set_value("Yes").run()
        self.assertEqual(len(app.text_area), 3)
        self.assertFalse(any("Briefly explain" in f.label for f in app.text_area))
        app.text_area[0].set_value("word " * 26).run()
        next(b for b in app.button if b.label == "Save your instruction").click().run()
        self.assertEqual(app.session_state.questionnaire_stage, 2)
        self.assertTrue(any("25 words" in x.value for x in app.warning))
        self.assertEqual(len(app.text_area[0].value.split()), 26)

    def test_page_four_does_not_repeat_the_earlier_norm_picker(self):
        app = self.app(True)
        app.session_state.answers["retrieval_plan_review"] = {"groups": [
            {"decision": "Yes", "social_information": "Keep the doorway clear."}]}
        app.sidebar.selectbox[1].select("4. Claims and instructions").run()
        self.assertFalse(any(s.label.startswith("Use a social norm") for s in app.selectbox))
        self.assertFalse(any(b.label == "Add to answer" for b in app.button))
        self.assertEqual(len(app.text_area), 0)
        self.assertEqual(len([m for m in app.markdown if m.value.startswith("**Claim ")]), 6)
        self.assertEqual(len(app.get("button_group")), 18)
        self.assertEqual(len(app.multiselect), 6)
        self.assertEqual(len(app.checkbox), 0)

    def test_page_three_previous_answers_keep_one_bullet_per_field(self):
        app = self.app(True)
        app.session_state.answers["retrieval_plan_review"] = {"groups": [{
            "group_id": "R1", "decision": "Yes", "field_ids": ["scene.place", "scene.condition"],
            "social_information": "Let people finish using the doorway.",
        }]}
        app.sidebar.selectbox[1].select("3. Space and robot action").run()
        text = [m.value for m in app.markdown]
        self.assertTrue(any("Answer 1: Let people" in x for x in text))
        self.assertGreaterEqual(len([x for x in text if x.startswith("- ")]), 2)

    def test_instruction_checkboxes_allow_multiple_people_and_exclusive_no_support(self):
        app = self.app(True)
        app.session_state.answers["retrieval_plan_review"] = {"groups": [{
            "group_id": group_id, "decision": "Yes", "field_ids": ["scene.place"],
            "social_information": "Keep the doorway clear.",
        } for group_id in ("R1", "R2")]}
        app.sidebar.selectbox[1].select("3. Space and robot action").run()
        self.assertEqual(len(app.multiselect), 0)
        support_key = "instruction_B0_motion_supporting_combinations"
        self.check_choice(app, support_key, "R1")
        app.run()
        self.check_choice(app, support_key, "R2")
        app.run()
        self.assertEqual(app.session_state[support_key], ["R1", "R2"])
        self.check_choice(app, support_key, "__none_of_them_above__")
        app.run()
        self.assertEqual(app.session_state[support_key], ["__none_of_them_above__"])
        self.check_choice(app, support_key, "R1")
        app.run()
        self.assertEqual(app.session_state[support_key], ["R1"])
        app.radio[0].set_value("Yes").run()
        people_key = "instruction_B0_communication_people"
        self.check_choice(app, people_key, "P#1")
        app.run()
        self.check_choice(app, people_key, "P#2")
        app.run()
        self.assertEqual(app.session_state[people_key], ["P#1", "P#2"])
        self.assertEqual(app.session_state[support_key], ["R1"])
        self.assertEqual(len(app.multiselect), 0)
        self.assertEqual(list(app.exception), [])

    def test_instruction_review_claims_use_exclusive_dropdowns(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("4. Claims and instructions").run()
        key = "prepared_action_1_support"
        app.multiselect(key=key).set_value(["Claim 1", "Claim 2"]).run()
        self.assertEqual(app.session_state[key], ["Claim 1", "Claim 2"])
        app.multiselect(key=key).set_value(["Claim 1", "Claim 2", "None of the above"]).run()
        self.assertEqual(app.session_state[key], ["None of the above"])
        app.multiselect(key=key).set_value(["None of the above", "Claim 1"]).run()
        self.assertEqual(app.session_state[key], ["Claim 1"])
        self.assertEqual(app.session_state["prepared_action_2_support"], [])
        self.assertEqual(list(app.exception), [])

    def test_all_detail_sets_must_be_answered_and_missing_addition_saves_with_the_page(self):
        app = self.enter_body()
        self.finish_people(app)
        next(r for r in app.radio if r.label == "Attention check: Please select No.").set_value("No")
        app.radio[0].set_value("No")
        next(b for b in app.button if b.label == "Save and continue").click().run()
        self.assertEqual(app.session_state.questionnaire_stage, 1)
        self.assertTrue(any("Review detail set" in w.value for w in app.warning))
        for group in app.get("button_group"):
            group.set_value("No")
        app.radio[0].set_value("Yes").run()
        plan = app.session_state["retrieval_plan_B0"]
        next(g for g in plan["groups"] if g["group_id"] == "U1")["field_ids"] = ["scene.place"]
        app.session_state["retrieval_plan_B0"] = plan
        app.run()
        app.text_input[0].set_value("shared doorway")
        app.text_area[0].set_value("Let people finish passing through the doorway.")
        next(b for b in app.button if b.label == "Save and continue").click().run()
        self.assertEqual(app.session_state.questionnaire_stage, 2)
        saved = app.session_state.answers["retrieval_plan_review"]
        self.assertEqual(saved["answer_format"], "retrieval_plan_review_v5_all_cards")
        added = next(g for g in saved["groups"] if g["group_id"] == "U1")
        self.assertEqual(added["field_ids"], ["scene.place"])
        self.assertEqual(added["search_phrases"][0]["source_field_ids"], ["scene.place"])

    def test_page_six_shows_all_cards_and_three_short_answers_per_card(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("5. Compare related images").run()
        cards = [m for m in app.markdown if m.value.startswith("### Review ")]
        self.assertEqual(len(cards), 3)
        self.assertEqual(len(app.text_area), len(cards) * 4)
        self.assertFalse(any(b.label in ("Save and next image", "Previous image") for b in app.button))
        selected = app.session_state.answers["comparison_assignment"]["selected_ids"][:]
        app.run()
        self.assertEqual(selected, app.session_state.answers["comparison_assignment"]["selected_ids"])
        app.text_area[1].set_value("word " * 26).run()
        next(b for b in app.button if b.label == "Save and finish").click().run()
        self.assertNotIn("exit", app.query_params)
        self.assertTrue(any("25 words" in x.value for x in app.warning))
        app.text_area[1].set_value("word " * 25).run()
        next(b for b in app.button if b.label == "Save and finish").click().run()
        self.assertEqual(app.query_params["exit"], "preview_complete")

    def test_designer_starts_on_information_sheet_for_any_image(self):
        for scene, image in [("hospital_031", "B0"), ("campus_001", "B0")]:
            app = AppTest.from_file(str(APP), default_timeout=30)
            app.query_params.update({"scene": scene, "image": image, "designer": "1"})
            app.run()
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state.preview_stage, -1)
            self.assertEqual(app.title[0].value, "Start here")
            self.assertFalse(any(h.value == "1. Review" for h in app.subheader))
        self.progress.assert_not_called()

    def test_social_information_limit_keeps_text_and_blocks_save_at_26_words(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("2. User Answer").run()
        app.get("button_group")[0].set_value("Yes").run()
        long_text = " ".join(["word"] * 26)
        app.text_area[0].set_value(long_text).run()
        self.assertTrue(any(c.value == "26 / 25 words" for c in app.caption))
        next(b for b in app.button if b.label == "Save and continue").click().run()
        self.assertEqual(app.session_state.questionnaire_stage, 1)
        self.assertEqual(app.text_area[0].value, long_text)
        self.assertTrue(any("25 words" in warning.value for warning in app.warning))
        app.text_area[0].set_value(" ".join(["word"] * 25)).run()
        next(b for b in app.button if b.label == "Save and continue").click().run()
        self.assertEqual(app.session_state.questionnaire_stage, 2)
        self.assertEqual(list(app.exception), [])

    def test_missing_combination_draft_cannot_save_over_limit(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("2. User Answer").run()
        plan = app.session_state["retrieval_plan_B0"]
        plan["phase"] = "summary"
        for group in plan["groups"]:
            group["decision"] = "No"
        plan["draft"] = {
            "group_id": "U1", "proposal_field_ids": [],
            "field_ids": ["scene.place"], "search_phrases": [],
            "social_information": "", "decision": "Added",
        }
        app.session_state["retrieval_plan_B0"] = plan
        app.run()
        app.radio[0].set_value("Yes").run()
        app.text_input[0].set_value("shared doorway")
        app.text_area[0].set_value(" ".join(["word"] * 26)).run()
        next(b for b in app.button if b.label == "Save and continue").click().run()
        self.assertEqual(app.session_state.questionnaire_stage, 1)
        self.assertNotIn("retrieval_plan_review", app.session_state.answers)
        self.assertTrue(any("25 words" in w.value for w in app.warning))
        self.assertEqual(list(app.exception), [])

    def test_start_page_has_intro_and_smaller_nested_headings(self):
        app = self.app()
        self.assertEqual(app.title[0].value, "Start here")
        text = "\n".join(m.value for m in app.markdown)
        self.assertIn("We want robots and people to share public spaces comfortably.", text)
        self.assertIn("movement instructions", text)
        self.assertIn("The video below shows an example of robots in a hospital.", text)
        self.assertNotIn("You will review AI-generated images of places shared by people and a robot", text)
        self.assertIn("## INFORMATION SHEET FOR PARTICIPANTS", text)
        self.assertIn("#### Title of project", text)
        self.assertIn("#### What is the purpose of the project?", text)
        self.assertIn("## CONSENT FORM FOR PARTICIPANTS", text)

    def test_every_exit_shows_its_code_and_return_url(self):
        for outcome, code in [("completed", "CHFT2RMF"), ("attention_failed", "C1E1NEOX"),
                              ("no_consent", "C1FLU6PE"), ("screened_out", "CII5ZLNK")]:
            with self.subTest(outcome=outcome):
                app = AppTest.from_file(str(APP), default_timeout=30)
                app.query_params["exit"] = outcome
                app.run()
                self.assertEqual(list(app.exception), [])
                self.assertTrue(any(block.value == code for block in app.code))
                self.assertTrue(any(f"cc={code}" in caption.value for caption in app.caption))
                self.assertTrue(app.get("link_button"))
        self.progress.assert_not_called()

    def test_space_page_explains_view_controls_and_empty_norms(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("3. Space and robot action").run()
        self.assertEqual(list(app.exception), [])
        text = "\n".join(m.value for m in app.markdown)
        self.assertIn("drag to rotate", text)
        self.assertIn("Your previous answer:", text)
        self.assertTrue(any("No social norms were saved" in caption.value for caption in app.caption))

    def test_no_consent_moves_to_exit_page(self):
        app = self.app()
        self.assertEqual(len(app.radio), 1)
        app.radio[0].set_value("No").run()
        self.assertNotIn("exit", app.query_params)
        app.button(key="confirm_consent").click().run()
        self.assertEqual(app.query_params["exit"], "no_consent")
        self.assertEqual(len(app.radio), 0)
        app.run()
        self.assertEqual(len(app.radio), 0)
        self.assertEqual(list(app.exception), [])
        self.progress.assert_not_called()

    def test_consent_and_attitude_have_separate_submissions(self):
        app = self.app()
        self.assertEqual(len(app.radio), 1)
        self.assertEqual(len(app.get("download_button")), 0)
        self.assertFalse(any("YOU WILL BE GIVEN" in m.value for m in app.markdown))
        app.radio[0].set_value("Yes").run()
        self.assertEqual(len(app.radio), 1)
        app.button(key="confirm_consent").click().run()
        self.assertTrue(app.session_state.consent_locked)
        self.assertEqual(len(app.radio), 1)
        self.assertTrue(app.radio[0].label.startswith("How do you feel"))
        self.assertFalse(any(h.value == "Scene review" for h in app.subheader))
        app.radio[0].set_value(app.radio[0].options[-1]).run()
        self.assertNotIn("exit", app.query_params)
        # A mistaken click is reversible until Submit.
        app.radio[0].set_value("Very positive").run()
        self.assertNotIn("exit", app.query_params)
        app.radio[0].set_value(app.radio[0].options[-1]).run()
        app.button(key="submit_robot_attitude").click().run()
        self.assertEqual(app.query_params["exit"], "screened_out")
        self.assertEqual(len(app.radio), 0)
        self.assertEqual(self.progress.call_args.kwargs["status"], "screened_out")

    def test_consent_save_failure_does_not_advance_or_create_a_new_response(self):
        app = self.app()
        self.progress.side_effect = ResponseStorageError("offline")
        app.radio[0].set_value("Yes").run()
        app.button(key="confirm_consent").click().run()
        first = self.progress.call_args
        self.assertTrue(app.error)
        self.assertFalse(app.session_state.page_zero_complete)
        self.progress.side_effect = None
        app.run()
        self.assertTrue(app.radio[0].disabled)
        app.button(key="confirm_consent").click().run()
        self.assertEqual(self.progress.call_args, first)
        self.assertTrue(app.session_state.page_zero_complete)
        self.assertTrue(app.radio[0].label.startswith("How do you feel"))

    def enter_body(self):
        app = self.app()
        app.radio[0].set_value("Yes").run()
        app.button(key="confirm_consent").click().run()
        app.radio[0].set_value("Somewhat positive").run()
        app.button(key="submit_robot_attitude").click().run()
        return app

    def through_combinations(self, app):
        self.finish_people(app)
        for group in app.get("button_group"):
            group.set_value("No")
        app.run()
        app.radio[0].set_value("No").run()

    def check_choice(self, app, group_key, option, value=True):
        key = f"{group_key}_check_{hashlib.sha256(option.encode()).hexdigest()[:12]}"
        app.checkbox(key=key).set_value(value)

    def finish_people(self, app):
        scene_id = app.session_state.scene_id
        people = app.session_state.dataset_study["scenes"][scene_id]["review_person_ids"]
        for person_id in people[:-1]:
            next(g for g in app.get("button_group") if g.key == f"compact_{scene_id}_{person_id}_quality_rating").set_value(4).run()
            app.button(key=f"next_person_{scene_id}_{person_id}").click().run()
        next(g for g in app.get("button_group") if g.key == f"compact_{scene_id}_{people[-1]}_quality_rating").set_value(4).run()
        app.button(key=f"finish_people_{scene_id}").click().run()

    def test_participant_required_answers_and_complete_submission(self):
        stored = StoredResponse("test-receipt", '{"response_id":"test-receipt"}', "supabase")
        with patch("user_study.storage.storage_backend", return_value="supabase"), \
             patch("user_study.storage.storage_is_ready", return_value=True), \
             patch("user_study.storage.save_response", side_effect=[ResponseStorageError("test failure"), stored]) as save:
            app = self.enter_body()
            self.assertFalse(any(b.label == "Save and continue" for b in app.button))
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
            self.check_choice(app, "instruction_B0_motion_supporting_combinations", "__none_of_them_above__")
            app.radio[0].set_value("No")
            app.radio[1].set_value("No")
            next(b for b in app.button if b.label == "Save your instruction").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 4)
            next(b for b in app.button if b.label == "Save and continue").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 4)
            for group in app.get("button_group"):
                group.set_value(4)
            next(r for r in app.radio if r.label == "Attention check: Please select Yes.").set_value("Yes")
            next(b for b in app.button if b.label == "Save and continue").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 4)
            for index in range(1, 7):
                app.multiselect(key=f"prepared_action_{index}_support").set_value(["Claim 1"])
            next(b for b in app.button if b.label == "Save and continue").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 8)
            next(b for b in app.button if b.label.startswith("Save and ")).click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 8)
            for field in app.text_area:
                field.set_value("No change is needed.")
            app.radio[0].set_value("Not sure")
            next(b for b in app.button if b.label == "Save and finish").click().run()
            self.assertNotIn("exit", app.query_params)
            self.assertTrue(app.error)
            next(b for b in app.button if b.label == "Save and finish").click().run()
            self.assertEqual(app.session_state.questionnaire_stage, 9)
            self.assertEqual(app.query_params["exit"], "completed")
            self.assertEqual(save.call_count, 2)
            self.assertEqual(save.call_args_list[0].kwargs["response_id"], save.call_args_list[1].kwargs["response_id"])
            payload = save.call_args.args[0]
            self.assertTrue(all(person["overall_quality_rating"] == 4 for person in payload["answers"]["compact_scene_review"]["people"].values()))
            self.assertFalse(payload["answers"]["independent_instruction"]["separate_explanation_questions_shown"])
            self.assertNotIn("motion_reason", payload["answers"]["independent_instruction"])
            self.assertEqual(len(payload["answers"]["counterfactual_scene_reviews"]), 3)
            self.assertEqual(len(payload["prepared_materials"]["claims"]["knowledge_items"]), 6)
            self.assertEqual(len(payload["prepared_materials"]["instructions"]["instructions"]), 6)
            self.assertTrue(payload["answers"]["counterfactual_scene_reviews"])
            self.assertEqual(set(payload["answers"]["attention_checks"]), {"page_2", "page_4", "page_5_comparison_2"})
            self.assertTrue(all(c["passed"] for c in payload["answers"]["attention_checks"].values()))
            self.assertGreater(self.progress.call_count, 7)
            response_ids = {c.kwargs["response_id"] for c in self.progress.call_args_list}
            self.assertEqual(response_ids, {save.call_args.kwargs["response_id"]})
            self.assertTrue(app.success)
            self.assertEqual(len(app.text_input), 0)
            app.run()
            self.assertEqual(save.call_count, 2)
            self.assertEqual(len(app.radio), 0)

    def test_new_attention_checks_are_judged_only_when_saved(self):
        with patch("user_study.storage.storage_backend", return_value="supabase"), \
             patch("user_study.storage.storage_is_ready", return_value=True), \
             patch("user_study.storage.save_response") as save:
            for stage, label, wrong in [
                (4, "Attention check: Please select Yes.", "No"),
                (8, "Attention check: Please select Not sure.", "Yes"),
            ]:
                with self.subTest(stage=stage):
                    app = self.enter_body()
                    app.session_state.questionnaire_stage = stage
                    if stage == 8:
                        app.session_state.counterfactual_index = 2
                    app.run()
                    radio = next(r for r in app.radio if r.label == label)
                    next(b for b in app.button if b.label.startswith("Save and ")).click().run()
                    self.assertEqual(app.session_state.questionnaire_stage, stage)
                    self.assertTrue(app.warning)
                    next(r for r in app.radio if r.label == label).set_value(wrong)
                    if stage == 4:
                        app.run()
                    self.assertNotIn("exit", app.query_params)
                    next(b for b in app.button if b.label.startswith("Save and ")).click().run()
                    self.assertEqual(app.query_params["exit"], "attention_failed")
                    self.assertEqual(len(app.radio), 0)
                    self.assertEqual(len(app.text_input), 0)
                    self.assertTrue(any(h.value == "Attention check not passed" for h in app.title))
                    app.query_params.pop("exit")
                    app.run()
                    self.assertEqual(len(app.radio), 0)
            save.assert_not_called()

    def test_final_attention_check_is_inside_second_card_not_last_card(self):
        app = self.app(True)
        app.sidebar.selectbox[1].select("5. Compare related images").run()
        cards = [block for block in app.get("flex_container")
                 if str(getattr(block, "key", "")).endswith("_card") and str(getattr(block, "key", "")).startswith("comparison_")]
        self.assertEqual(len(cards), 3)
        self.assertEqual(len(cards[0].radio), 0)
        self.assertEqual(len(cards[1].radio), 1)
        self.assertEqual(cards[1].radio[0].label, "Attention check: Please select Not sure.")
        self.assertEqual(len(cards[2].radio), 0)

    def test_designer_finish_has_a_separate_preview_exit(self):
        with patch("user_study.storage.save_response") as save:
            app = self.app(True)
            app.sidebar.selectbox[1].select("5. Compare related images").run()
            button = next(b for b in app.button if b.label == "Save and finish")
            button.click().run()
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.query_params["exit"], "preview_complete")
            self.assertTrue(any(h.value == "Preview complete" for h in app.title))
            self.assertEqual(len(app.sidebar.selectbox), 0)
            self.assertEqual(len(app.text_input), 0)
            self.assertTrue(app.success)
            save.assert_not_called()
            app.run()
            self.assertTrue(app.success)
            self.assertFalse(any(b.label == "Review this image again" for b in app.button))
            self.assertTrue(app.get("link_button"))

    def test_completion_url_alone_does_not_claim_a_confirmed_save(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params["exit"] = "completed"
        app.run()
        self.assertEqual(list(app.exception), [])
        self.assertFalse(app.success)
        self.assertTrue(app.info)
        self.assertEqual(len(app.radio), 0)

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
