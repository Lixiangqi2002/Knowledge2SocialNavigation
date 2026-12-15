"""Each questionnaire exit must use its own Prolific completion code."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from user_study import app


class ProlificPathTests(unittest.TestCase):
    def test_completion_codes_are_distinct(self) -> None:
        paths = {
            app.PROLIFIC_NO_CONSENT_URL: "C1FLU6PE",
            app.PROLIFIC_SCREENOUT_URL: "CII5ZLNK",
            app.PROLIFIC_ATTENTION_URL: "C1E1NEOX",
            app.PROLIFIC_COMPLETION_URL: "CHFT2RMF",
        }
        self.assertEqual(len(paths), 4)
        for url, code in paths.items():
            self.assertEqual(
                url, f"https://app.prolific.com/submissions/complete?cc={code}"
            )

    def test_real_exit_redirects_and_keeps_a_fallback_link(self) -> None:
        with patch.object(app.st, "info"), patch.object(app.st, "link_button") as link, \
                patch.object(app.st, "html") as html:
            app.render_prolific_exit(
                app.PROLIFIC_COMPLETION_URL, "Finished.", auto_redirect=True
            )
        self.assertEqual(link.call_args.args[1], app.PROLIFIC_COMPLETION_URL)
        self.assertIn(app.PROLIFIC_COMPLETION_URL, html.call_args.args[0])
        self.assertTrue(html.call_args.kwargs["unsafe_allow_javascript"])

    def test_preview_has_no_automatic_redirect(self) -> None:
        with patch.object(app.st, "info"), patch.object(app.st, "link_button"), \
                patch.object(app.st, "html") as html:
            app.render_prolific_exit(
                app.PROLIFIC_NO_CONSENT_URL, "Stopped.", auto_redirect=False
            )
        html.assert_not_called()


if __name__ == "__main__":
    unittest.main()
