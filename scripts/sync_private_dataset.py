"""Upload only maintained questionnaire assets to a private HF Dataset.

Upload the complete current set and verify every remote file against local bytes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatch
import hashlib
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
    ".image_proposal.json", ".knowledge_claims.json", ".knowledge_instructions.json",
)
STEM = re.compile(r"B0|C\d+_A\d+")
INCLUDE = [
    "*/*/*.png", "*/*/*.txt", "*/*/*_human_orientation.json",
    "*/*/*_human_pose.json", "*/*/*_person_review.json",
    "*/*/*.depth.json", "*/*/*.image_generation.json",
    "*/*/*.yoloe_bbox.json", "*/*/*.yoloe_mask.npz",
    "*/*/*.image_proposal.json", "*/*/*.knowledge_claims.json",
    "*/*/*.knowledge_instructions.json",
]


def selected_files(root: Path, include_proposals: bool = False) -> tuple[list[str], Counter[str]]:
    paths: list[str] = []
    counts: Counter[str] = Counter()
    include = INCLUDE
    for file in root.rglob("*"):
        if not file.is_file():
            continue
        relative = file.relative_to(root).as_posix()
        parts = relative.split("/")
        if len(parts) != 3 or parts[0] not in {"campus", "hospital"}:
            continue
        if not re.fullmatch(rf"{parts[0]}_\d{{3}}", parts[1]):
            continue
        for suffix in REQUIRED_SUFFIXES:
            if not parts[2].endswith(suffix):
                continue
            stem = parts[2][:-len(suffix)]
            if STEM.fullmatch(stem):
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


def verify_remote(api: HfApi, repo: str, root: Path, paths: list[str]) -> None:
    files = {item.path: item for item in api.list_repo_tree(
        repo, repo_type="dataset", recursive=True
    ) if hasattr(item, "size")}
    errors = []
    for relative in paths:
        remote = files.get(relative)
        content = (root / relative).read_bytes()
        if remote is None or remote.size != len(content):
            errors.append(f"Missing file or different size: {relative}")
            continue
        expected = (hashlib.sha256(content).hexdigest() if remote.lfs else
                    hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest())
        actual = remote.lfs.sha256 if remote.lfs else remote.blob_id
        if actual != expected:
            errors.append(f"Different content: {relative}")
    if errors:
        raise ValueError(f"Remote verification failed ({len(errors)}): {errors[:10]}")
    print(f"Verified {len(paths)} remote files against local content hashes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--upload", action="store_true", help="Actually create and upload")
    parser.add_argument("--include-proposals", action="store_true",
                        help="Compatibility option; all proposal files are always included")
    parser.add_argument("--verify", action="store_true", help="Verify remote file hashes")
    args = parser.parse_args()
    paths, counts = selected_files(args.source, args.include_proposals)
    print(f"Selected {len(paths)} files from {EXPECTED_IMAGES} images")
    print(" ".join(f"{suffix}={counts[suffix]}" for suffix in REQUIRED_SUFFIXES), flush=True)
    if not args.upload and not args.verify:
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
    if args.upload:
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(
            repo_id=args.repo, folder_path=args.source, repo_type="dataset",
            allow_patterns=INCLUDE,
        )
    if args.verify:
        verify_remote(api, args.repo, args.source, paths)


if __name__ == "__main__":
    main()
