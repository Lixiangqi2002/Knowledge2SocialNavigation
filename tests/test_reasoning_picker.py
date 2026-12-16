"""Keep the raw image stable while choosing people and detail fields."""
from pathlib import Path
import unittest

from user_study.app import reasoning_picker_fields, social_information_too_long, word_count


class ReasoningPickerTests(unittest.TestCase):
    def test_fields_keep_full_reviewed_source_labels_and_text(self):
        sources = {
            "P#4.now.social_cues": "P#4 · Now · Gaze, gestures, and posture: Walking beside P#3 and looking down toward her cane.",
            "P#4.next.activity": "P#4 · Next · Activity: Continue walking beside P#3.",
            "scene.place": "Scene · Place: Hospital corridor.",
        }
        scopes, fields = reasoning_picker_fields(sources)
        self.assertEqual(set(scopes), {"P#4", "Scene"})
        for field_id, text in sources.items():
            self.assertEqual(fields[field_id]["full_text"], text)
            self.assertEqual(fields[field_id]["source_label"] + ": " + fields[field_id]["text"], text)

    def test_selected_bullets_can_remove_and_sync_fields(self):
        source = (Path(__file__).resolve().parents[1] / "src/user_study/app.py").read_text()
        self.assertIn("text.textContent = field.full_text", source)
        self.assertIn("remove.setAttribute('aria-label', 'Remove ' + field.full_text)", source)
        self.assertIn("renderPanel(); renderSelected(); sync();", source)

    def test_word_limit_counts_ids_and_hyphenated_words_once(self):
        self.assertEqual(word_count("  P#1\n waits\tfor a wheelchair-user.  "), 5)
        self.assertFalse(social_information_too_long("word " * 25))
        self.assertTrue(social_information_too_long("word " * 26))

    def test_picker_does_not_dim_or_recreate_an_unchanged_image(self):
        source = (Path(__file__).resolve().parents[1] / "src/user_study/app.py").read_text()
        picker = source.split("REASONING_IMAGE_PICKER =", 1)[1].split("MOVEMENT_STATUS_OPTIONS", 1)[0]
        self.assertNotIn("style.filter", picker)
        self.assertNotIn("background-image:", picker)
        self.assertIn("prior.dataset.fieldRevision === fieldRevision", picker)
        self.assertIn("getAttribute('src') === data.image) return;", picker)
        self.assertLess(picker.index("getAttribute('src') === data.image) return;"),
                        picker.index("if (prior) prior.remove();"))
        self.assertIn("border-color: var(--person-color)", picker)
