"""A short entry-page overview with the complete information sheet available."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from user_study.participant_privacy import participant_text

HERE = Path(__file__).resolve().parent
SUMMARY_VERSION = "short-overview-2026-12-16-v2"
INFORMATION_SUMMARY = """## INFORMATION SHEET FOR PARTICIPANTS

#### Knowledge-Grounded Robot Social Navigation

King's College London is studying how robots can share spaces with people.

- **What you will do:** Review AI-generated scenes, check descriptions, rate personal space, and suggest robot actions. You will also review social information and compare up to three related conditions. You will not control a real robot.
- **Your choice:** Taking part is voluntary. You can stop by closing the page, without giving a reason. Submitted page answers are saved, even before final submission.
- **Your data:** We save your answers, image IDs, timestamps, a random response ID, and your Prolific ID when supplied. Your Prolific ID is a code assigned by Prolific. We use it only to match and manage study submissions, not to find out who you are. We do not ask for your name or contact details, or record your voice or video. Do not put identifying details in answers. Your Prolific ID will not appear in research reports.
- **Removing answers:** Contact the research team with your Prolific ID. Removal may no longer be possible after the ID link is removed or results are combined.

Questions: [xiangqi.1.li@kcl.ac.uk](mailto:xiangqi.1.li@kcl.ac.uk). Supervisor: [oya.celiktutan@kcl.ac.uk](mailto:oya.celiktutan@kcl.ac.uk). Concerns: [rec@kcl.ac.uk](mailto:rec@kcl.ac.uk).

You can read the full information sheet below or download it for later. Downloading is optional.
"""


def full_information_text() -> str:
    """Use the same current privacy wording online and in the PDF."""
    text = participant_text((HERE / "participant_information.md").read_text(encoding="utf-8"))
    return text.replace("YOU WILL BE GIVEN A COPY OF THIS INFORMATION SHEET", "").strip()


def information_pdf() -> bytes:
    """Reject a stale PDF rather than offering a different privacy statement."""
    metadata = json.loads((HERE / "assets/participant_information_pdf.json").read_text())
    pdf = (HERE / "assets/participant_information.pdf").read_bytes()
    text_hash = hashlib.sha256(full_information_text().encode()).hexdigest()
    if metadata["full_text_sha256"] != text_hash or metadata["pdf_sha256"] != hashlib.sha256(pdf).hexdigest():
        raise ValueError("The information sheet PDF needs to be rebuilt.")
    return pdf
