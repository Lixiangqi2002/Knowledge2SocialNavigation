"""Build the downloadable full sheet. Requires reportlab only at build time."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from user_study.participant_intro import full_information_text


def main() -> None:
    text = full_information_text()
    destination = ROOT / "src/user_study/assets/participant_information.pdf"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("SheetBody", parent=styles["BodyText"], fontSize=10,
                              leading=14, spaceAfter=7, alignment=TA_LEFT))
    styles.add(ParagraphStyle("SheetHeading", parent=styles["Heading2"], fontSize=11,
                              leading=15, spaceBefore=11, spaceAfter=6, keepWithNext=True))
    story = []
    for block in re.split(r"\n\s*\n", text):
        if block.startswith("## "):
            heading = block.removeprefix("## ").strip()
            style = styles["Title"] if heading == "INFORMATION SHEET FOR PARTICIPANTS" else styles["SheetHeading"]
            story.append(Paragraph(escape(heading), style))
        elif re.fullmatch(r"\*\*[^\n]+\*\*", block):
            story.append(Paragraph(escape(block[2:-2]), styles["SheetHeading"]))
        else:
            safe = escape(block).replace("\n", "<br/>")
            safe = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", safe)
            story.append(Paragraph(safe, styles["SheetBody"]))
    story.append(Spacer(1, 5 * mm))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#606974"))
        canvas.drawString(19 * mm, 13 * mm, "Knowledge-Grounded Robot Social Navigation | Full information sheet")
        canvas.drawRightString(191 * mm, 13 * mm, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(str(destination), pagesize=A4, rightMargin=19 * mm,
                      leftMargin=19 * mm, topMargin=18 * mm, bottomMargin=21 * mm,
                      title="Participant Information Sheet - Knowledge-Grounded Robot Social Navigation",
                      author="Knowledge2SocNav research team").build(story, onFirstPage=footer, onLaterPages=footer)
    metadata = {"full_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "pdf_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
    # This generated metadata binds the distributable to its exact source text.
    destination.with_name("participant_information_pdf.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
