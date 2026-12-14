"""Build a self-contained local questionnaire prototype."""

from __future__ import annotations

import base64
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
TEMPLATE = HERE / "questionnaire_prototype.template.html"
OUTPUT = HERE / "questionnaire_prototype.html"


def data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    media_type = "image/png" if suffix == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def main() -> None:
    study = json.loads((DATA_DIR / "study.json").read_text(encoding="utf-8"))
    candidates = json.loads(
        (DATA_DIR / "knowledge_candidates.json").read_text(encoding="utf-8")
    )
    images = {
        scene_id: data_url(DATA_DIR / scene["image"])
        for scene_id, scene in study["scenes"].items()
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "__STUDY_JSON__": json.dumps(study, ensure_ascii=False),
        "__CANDIDATES_JSON__": json.dumps(candidates, ensure_ascii=False),
        "__IMAGES_JSON__": json.dumps(images),
    }
    for key, value in replacements.items():
        html = html.replace(key, value.replace("</", "<\/"))
    OUTPUT.write_text(html, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()

