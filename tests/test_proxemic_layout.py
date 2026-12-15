"""The view toolbar must stay outside the bordered 3D card."""
from html.parser import HTMLParser
from pathlib import Path
import unittest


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
                    kind = attrs.get("class", attrs.get("id", "div"))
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
