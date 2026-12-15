"""Upload only maintained questionnaire assets to a private HF Dataset.

Run again after image_proposal.json files arrive. The current ten asset
classes must still be complete for all 1,151 images before either upload.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatch
from pathlib import Path
import re

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError


DEFAULT_SOURCE = Path("/data/code/Know2SocNav/data/knowledge_graph_image_generation")
DEFAULT_REPO = "SelinaXiangqi/knowledge-to-social-navigation-assets"
EXPECTED_IMAGES = 1151
REQUIRED_SUFFIXES = (
    "_depth.png", "_human_orientation.json", "_human_pose.json",
    "_person_review.json", ".depth.json", ".image_generation.json",
    ".txt", ".png", ".yoloe_bbox.json", ".yoloe_mask.npz",
)
OPTIONAL_SUFFIX = ".image_proposal.json"
STEM = re.compile(r"B0|C\d+_A\d+")
INCLUDE = [
    "*/*/*.png", "*/*/*.txt", "*/*/*_human_orientation.json",
    "*/*/*_human_pose.json", "*/*/*_person_review.json",
    "*/*/*.depth.json", "*/*/*.image_generation.json",
    "*/*/*.yoloe_bbox.json", "*/*/*.yoloe_mask.npz",
]


def selected_files(root: Path, include_proposals: bool = False) -> tuple[list[str], Counter[str]]:
    paths: list[str] = []
    counts: Counter[str] = Counter()
    include = [*INCLUDE, "*/*/*.image_proposal.json"] if include_proposals else INCLUDE
    for file in root.rglob("*"):
        if not file.is_file():
            continue
        relative = file.relative_to(root).as_posix()
        parts = relative.split("/")
        if len(parts) != 3 or parts[0] not in {"campus", "hospital"}:
            continue
        if not re.fullmatch(rf"{parts[0]}_\d{{3}}", parts[1]):
            continue
        for suffix in (*REQUIRED_SUFFIXES, OPTIONAL_SUFFIX):
            if not parts[2].endswith(suffix):
                continue
            stem = parts[2][:-len(suffix)]
            if STEM.fullmatch(stem):
                if suffix == OPTIONAL_SUFFIX and not include_proposals:
                    counts[suffix] += 1
                    break
                paths.append(relative)
                counts[suffix] += 1
                break
    for suffix in REQUIRED_SUFFIXES:
        if counts[suffix] != EXPECTED_IMAGES:
            raise ValueError(f"{suffix}: expected {EXPECTED_IMAGES}, found {counts[suffix]}")
    matched_by_upload = {
        file.relative_to(root).as_posix()
        for file in root.rglob("*") if file.is_file()
        and any(fnmatch(file.relative_to(root).as_posix(), pattern) for pattern in include)
    }
    if matched_by_upload != set(paths):
        extras = sorted(matched_by_upload - set(paths))
        raise ValueError(f"Upload patterns include unexpected files: {extras[:5]}")
    return paths, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--upload", action="store_true", help="Actually create and upload")
    parser.add_argument("--include-proposals", action="store_true",
                        help="Also upload image_proposal.json files when they are final")
    args = parser.parse_args()
    paths, counts = selected_files(args.source, args.include_proposals)
    print(f"Selected {len(paths)} files from {EXPECTED_IMAGES} images")
    print(" ".join(f"{suffix}={counts[suffix]}" for suffix in (*REQUIRED_SUFFIXES, OPTIONAL_SUFFIX)))
    if not args.upload:
        print("Preflight only. Add --upload after logging in to the correct account.")
        return
    api = HfApi()
    owner = args.repo.split("/", 1)[0]
    identity = api.whoami().get("name")
    if identity != owner:
        raise PermissionError(f"Logged in as {identity!r}; target Dataset belongs to {owner!r}.")
    try:
        existing = api.repo_info(args.repo, repo_type="dataset")
    except RepositoryNotFoundError:
        existing = None
    if existing is not None and not existing.private:
        raise PermissionError("The existing Dataset is public; refusing upload.")
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_large_folder(
        repo_id=args.repo, folder_path=args.source, repo_type="dataset",
        allow_patterns=(
            [*INCLUDE, "*/*/*.image_proposal.json"]
            if args.include_proposals else INCLUDE
        ),
    )


if __name__ == "__main__":
    main()
