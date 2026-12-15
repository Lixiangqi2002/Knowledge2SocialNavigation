"""Copy participant text from the supplied Word file without paraphrasing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
TAG = "{" + NS["w"] + "}"


def paragraph(node: ET.Element) -> str:
    return "".join(
        part.text or "" if part.tag == TAG + "t" else
        "\n" if part.tag in {TAG + "br", TAG + "cr"} else
        "\t" if part.tag == TAG + "tab" else ""
        for part in node.iter()
    )


def extract(path: Path) -> dict:
    with ZipFile(path) as archive:
        body = ET.fromstring(archive.read("word/document.xml")).find("w:body", NS)
    sections = {"information": [], "consent": []}
    section = "information"
    statements = []
    for node in body:
        if node.tag == TAG + "p":
            text = paragraph(node)
            if not text.strip():
                continue
            if text.startswith("CONSENT FORM FOR PARTICIPANTS"):
                section = "consent"
            sections[section].append({"type": "paragraph", "text": text})
        elif node.tag == TAG + "tbl":
            rows = []
            for row in node.findall("w:tr", NS):
                cells = ["\n".join(paragraph(p) for p in cell.findall("w:p", NS))
                         for cell in row.findall("w:tc", NS)]
                rows.append(cells)
                if section == "consent" and cells and cells[0].startswith("I "):
                    statements.append(cells[0].replace(
                        "information sheet dated 2026/12/05", "information sheet above"
                    ))
            sections[section].append({"type": "table", "rows": rows})
    return {"source_filename": path.name,
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "information_blocks": sections["information"],
            "consent_blocks": sections["consent"],
            "consent_statements": statements,
            "authorized_text_replacement": {
                "from": "information sheet dated 2026/12/05", "to": "information sheet above"}}


def markdown(blocks: list[dict]) -> str:
    output = []
    for block in blocks:
        if block["type"] == "paragraph":
            text = block["text"]
            heading = (text.endswith("?") or text in {
                "INFORMATION SHEET FOR PARTICIPANTS", "Title of project", "Invitation Paragraph",
                "Incentives", "Data handling and confidentiality"})
            output.append(("## " if heading else "") + text)
        else:
            for cells in block["rows"]:
                output.append("**" + cells[0] + "**\n\n" + "\n\n".join(cells[1:]))
    return "\n\n".join(output) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    args = parser.parse_args()
    extracted = extract(args.document)
    destination = ROOT / "src/user_study"
    (destination / "participant_materials.json").write_text(
        json.dumps(extracted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (destination / "participant_information.md").write_text(
        markdown(extracted["information_blocks"]), encoding="utf-8")
    print(f"Copied {len(extracted['information_blocks'])} information blocks and "
          f"{len(extracted['consent_statements'])} consent statements from Word")


if __name__ == "__main__":
    main()
