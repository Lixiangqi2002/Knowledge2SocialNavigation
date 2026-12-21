"""Upload only maintained questionnaire assets to a private HF Dataset.

Upload the complete current set and verify every remote file against local bytes.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from user_study.release_catalog import read_catalog, asset_paths, DEFAULT_REVISION

DEFAULT_SOURCE = Path("/data/dataset/Know2SocNav")
DEFAULT_REPO = "SelinaXiangqi/knowledge-to-social-navigation-assets"


def selected_files(root: Path, include_proposals: bool = False) -> tuple[list[str], Counter[str]]:
    catalog = read_catalog(root / "manifest.json")
    paths = asset_paths(catalog)
    missing = [p for p in paths if not (root / p).is_file()]
    if missing:
        raise ValueError(f"Missing release files: {missing[:10]}")
    counts = Counter({"groups": len(catalog["groups"]), "main_images": len(catalog["groups"]),
                      "image_comparisons": sum(c["type"] == "image" for g in catalog["groups"] for c in g["counterfactuals"]),
                      "task_only": sum(c["type"] == "task_only" for g in catalog["groups"] for c in g["counterfactuals"])})
    return paths, counts


def verify_remote(api: HfApi, repo: str, root: Path, paths: list[str], revision: str = DEFAULT_REVISION) -> None:
    files = {item.path: item for item in api.list_repo_tree(
        repo, repo_type="dataset", recursive=True, revision=revision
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
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Immutable HF commit for verification")
    args = parser.parse_args()
    if args.verify and not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be an immutable HF commit SHA")
    paths, counts = selected_files(args.source, args.include_proposals)
    print(f"Selected {len(paths)} manifest-listed files")
    print(dict(counts), flush=True)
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
            allow_patterns=paths,
        )
    if args.verify:
        revision = api.repo_info(args.repo, repo_type="dataset").sha if args.upload else args.revision
        print(f"Verifying immutable HF commit {revision}", flush=True)
        verify_remote(api, args.repo, args.source, paths, revision)


if __name__ == "__main__":
    main()
