"""The information sheet and consent are copied from the supplied document."""
import json
from pathlib import Path
import unittest
from scripts.import_participant_document import extract, markdown

ROOT = Path(__file__).resolve().parents[1]


class ParticipantMaterialsTests(unittest.TestCase):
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
