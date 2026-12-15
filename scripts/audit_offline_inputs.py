"""Exercise the actual questionnaire adapter for every maintained image."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from user_study.dataset_study import build_dataset_study
from user_study.private_dataset import image_keys_from_folder


def main() -> None:
    root = ROOT / "data/knowledge_graph_image_generation"
    keys = image_keys_from_folder(root)
    counts = Counter()
    errors = []
    for group in sorted({group for group, _ in keys}):
        ids = [image for selected_group, image in keys if selected_group == group]
        try:
            study = build_dataset_study(group, ids, lambda image, suffix: root / group / f"{image}{suffix}")
            counts["groups"] += 1
            counts["groups_with_task_comparison"] += bool(study["task_counterfactuals"])
            for image, scene in study["scenes"].items():
                counts[scene["review_availability"]] += 1
                counts["images"] += 1
                counts["selected_people"] += len(scene["person_ids"])
                proposal = study["vlm_proposals"].get(image, {})
                if scene["review_availability"] != "ready":
                    errors.append(f"{group}/{image}: {scene['review_availability']}")
                for person in scene["person_ids"]:
                    if not proposal.get(person, {}).get("perception"):
                        errors.append(f"{group}/{image}/{person}: missing current fields")
                if not scene["whole_scene_description"] or not scene["robot_task"]:
                    errors.append(f"{group}/{image}: missing description or task")
        except Exception as exc:
            errors.append(f"{group}: {exc}")
    print(json.dumps({"counts": counts, "failed": len(errors), "errors": errors[:30]}, indent=2))
    if errors or counts["images"] != 1151:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
