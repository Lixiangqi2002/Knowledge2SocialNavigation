"""The information sheet and consent are copied from the supplied document."""
import json
from pathlib import Path
import unittest
from scripts.import_participant_document import extract, markdown
from user_study.participant_privacy import WITHDRAWAL_CUTOFF, WITHDRAWAL_CONTACT, CONSENT_WITHDRAWAL, DATA_RIGHTS_NOTICE, participant_text
from user_study.participant_intro import INFORMATION_SUMMARY, INTRO_PARAGRAPHS, full_information_text, information_pdf

ROOT = Path(__file__).resolve().parents[1]


class ParticipantMaterialsTests(unittest.TestCase):
    def test_short_overview_keeps_key_facts_and_full_pdf_is_current(self):
        self.assertLess(len(INFORMATION_SUMMARY.split()), 330)
        self.assertLess(len(INFORMATION_SUMMARY.split()), len(full_information_text().split()) / 3)
        for fact in ("voluntary", "Prolific ID", "a code assigned by Prolific",
                     "Submitted page answers are saved", "Withdrawal deadline",
                     "only to match and manage study submissions", "other information that directly identifies you",
                     "will not appear in research reports",
                     "xiangqi.1.li@kcl.ac.uk", "rec@kcl.ac.uk"):
            self.assertIn(fact, INFORMATION_SUMMARY)
        for removed in ("Time and payment", "Risks and use", "people needing assistance",
                        "pseudonymous", "fully anonymous", "20–45", "download"):
            self.assertNotIn(removed, INFORMATION_SUMMARY)
        self.assertTrue(information_pdf().startswith(b"%PDF-"))
        self.assertIn("Data Retention", full_information_text())
        self.assertIn("What if I have further questions, or if something goes wrong?", full_information_text())

    def test_approved_privacy_updates_do_not_make_false_anonymity_promises(self):
        materials = json.loads((ROOT / 'src/user_study/participant_materials.json').read_text())
        original = (ROOT / 'src/user_study/participant_information.md').read_text()
        notice = participant_text(original)
        statements = "\n".join(participant_text(s) for s in materials["consent_statements"])
        self.assertIn("other information that directly identifies you", notice)
        self.assertNotIn("pseudonymous", notice)
        self.assertNotIn("fully anonymous", notice)
        self.assertIn("only to match and manage", notice)
        self.assertNotIn("response record does not save a Prolific ID", notice)
        self.assertNotIn("It does not save a Prolific ID", notice)
        self.assertNotIn("response record does not contain your name or Prolific ID", notice)
        self.assertNotIn("response is anonymous", statements)
        self.assertNotIn("is not linked to my Prolific ID", statements)
        self.assertIn("My Prolific ID will not be published.", statements)
        self.assertEqual(len(materials["consent_statements"]), 11)

    def test_24_hour_withdrawal_policy_matches_summary_full_sheet_and_consent(self):
        materials = json.loads((ROOT / 'src/user_study/participant_materials.json').read_text())
        full = full_information_text()
        statements = "\n".join(participant_text(s) for s in materials["consent_statements"])
        self.assertIn(WITHDRAWAL_CUTOFF, INFORMATION_SUMMARY)
        self.assertIn(WITHDRAWAL_CUTOFF, full)
        self.assertIn(WITHDRAWAL_CONTACT, INFORMATION_SUMMARY)
        self.assertIn(WITHDRAWAL_CONTACT, full)
        self.assertIn(DATA_RIGHTS_NOTICE, full)
        self.assertIn(CONSENT_WITHDRAWAL, statements)
        for text in (INFORMATION_SUMMARY, full, statements):
            self.assertIn("within 24 hours of final submission", text)
            self.assertIn("After 24 hours", text)
            self.assertIn("through Prolific or email xiangqi.1.li@kcl.ac.uk", text)
            self.assertNotIn("After you click Save and finish, you cannot withdraw", text)
            self.assertNotIn("After I click Save and finish, I cannot withdraw", text)
        for old_claim in ("contact the research team and provide your Prolific ID",
                          "may not be able to find", "may be unable to remove", "people needing assistance"):
            self.assertNotIn(old_claim, full)
        self.assertNotIn("may not be able to find", statements)

    def test_intro_covers_movement_and_service_tasks_without_repeating_participant_instructions(self):
        intro = " ".join(INTRO_PARAGRAPHS)
        self.assertLess(len(intro.split()), 110)
        for idea in ("service tasks", "movement instructions", "respect their space", "video below"):
            self.assertIn(idea, intro)
        self.assertNotIn("You will review AI-generated images", intro)
        self.assertIn("The start page includes a short introductory video", full_information_text())
        self.assertNotIn("After reading this sheet and choosing whether to take part, you may watch", full_information_text())
        self.assertNotIn("shared indoor spaces", full_information_text())

    def test_rendered_information_contains_every_source_block(self):
        materials = json.loads((ROOT / 'src/user_study/participant_materials.json').read_text())
        rendered = (ROOT / 'src/user_study/participant_information.md').read_text()
        self.assertEqual(rendered, markdown(materials['information_blocks']))
        self.assertEqual(len(materials['consent_statements']), 11)
        self.assertIn('information sheet above', materials['consent_statements'][0])

    def test_exact_source_extraction(self):
        source = Path('/home/selina-xiangqi/Downloads/Consent Form Knowledge2SocNav - anonymous consent.docx')
        if not source.is_file():
            self.skipTest('Original Word file is present only on the research workstation')
        expected = json.loads((ROOT / 'src/user_study/participant_materials.json').read_text())
        self.assertEqual(extract(source), expected)
