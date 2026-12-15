"""The view toolbar must stay outside the bordered 3D card."""
from html.parser import HTMLParser
from pathlib import Path
import unittest
from user_study.proxemic_3d import scene_html


class ProxemicLayoutTests(unittest.TestCase):
    def test_toolbar_is_a_sibling_of_the_scene_card(self):
        template = (Path(__file__).resolve().parents[1] / "src/user_study/proxemic_scene.template.html").read_text()
        class Layout(HTMLParser):
            def __init__(self):
                super().__init__()
                self.stack = []
                self.parents = {}
            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if tag == "div":
                    kind = attrs.get("id", attrs.get("class", "div"))
                    if kind in ("view-controls", "stage"):
                        self.parents[kind] = self.stack[:]
                    self.stack.append(kind)
            def handle_endtag(self, tag):
                if tag == "div":
                    self.stack.pop()
        parsed = Layout()
        parsed.feed(template)
        self.assertEqual(parsed.parents["view-controls"], ["shared-proxemic-scene"])
        self.assertEqual(parsed.parents["stage"], ["shared-proxemic-scene"])
        toolbar_css = template.split(".view-controls {", 1)[1].split("}", 1)[0]
        self.assertNotIn("position: absolute", toolbar_css)
        self.assertIn("root.getBoundingClientRect().height", template)

    def test_paired_views_share_one_grid_row_and_keep_rgb_uncropped(self):
        markup, _ = scene_html(["P#1"], {}, ((255, 35, 70),), reference_image=b"png-test")
        self.assertIn('id="shared-proxemic-scene" class="paired-views"', markup)
        self.assertIn('class="reference-view"', markup)
        self.assertIn('src="data:image/png;base64,cG5nLXRlc3Q="', markup)
        self.assertIn('minmax(0, 1.12fr) minmax(0, 1fr)', markup)
        self.assertIn('object-fit: contain', markup)
        self.assertIn('.reference-view { grid-column: 1; grid-row: 2;', markup)
        self.assertIn('.stage { grid-column: 2; grid-row: 2;', markup)
        self.assertNotIn('__REFERENCE_PANEL__', markup)
        self.assertNotIn('__LAYOUT_CLASS__', markup)
        source = (Path(__file__).resolve().parents[1] / "src/user_study/app.py").read_text()
        self.assertIn('st.iframe(scene_markup, height="content")', source)

    def test_standalone_preview_still_works_without_a_reference(self):
        markup, _ = scene_html([], {}, ())
        self.assertNotIn('<div class="reference-view">', markup)
        self.assertIn('id="shared-proxemic-scene" class=""', markup)
