"""Read a pinned, manifest-defined questionnaire release from private HF."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from user_study.release_catalog import (
    DEFAULT_REVISION, GROUP, STEM, MAIN_SUFFIXES, read_catalog, entry_keys, group_entry,
)

DEFAULT_REPO = "SelinaXiangqi/knowledge-to-social-navigation-assets"

class PrivateImageDataset:
    def __init__(self, token: str, repo_id: str = DEFAULT_REPO, revision: str = DEFAULT_REVISION) -> None:
        if not token:
            raise ValueError("The private Dataset token is not configured.")
        if not revision or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("An immutable HF commit is required.")
        self.token, self.repo_id, self.revision = token, repo_id, revision

    def catalog(self):
        return _catalog(self.token, self.repo_id, self.revision)

    def image_keys(self) -> tuple[tuple[str, str], ...]:
        return entry_keys(self.catalog())

    def file(self, group: str, image_id: str, suffix: str) -> Path:
        if not GROUP.fullmatch(group) or not STEM.fullmatch(image_id) or suffix not in MAIN_SUFFIXES:
            raise ValueError("Invalid questionnaire asset selection.")
        entry = group_entry(self.catalog(), group)
        allowed = [entry['baseline_source_id'], *[x['id'] for x in entry['counterfactuals'] if x['type'] == 'image']]
        if image_id not in allowed:
            raise ValueError("This image is outside the release manifest.")
        root = _download_group(self.token, self.repo_id, self.revision, group)
        result = root / group / f"{image_id}{suffix}"
        if not result.is_file():
            raise FileNotFoundError(f"Study material is missing: {group}/{image_id}{suffix}")
        return result

@lru_cache(maxsize=8)
def _catalog(token: str, repo: str, revision: str):
    return read_catalog(Path(hf_hub_download(repo, "manifest.json", repo_type="dataset", token=token, revision=revision)))

@lru_cache(maxsize=32)
def _download_group(token: str, repo: str, revision: str, group: str) -> Path:
    return Path(snapshot_download(repo_id=repo, repo_type="dataset", token=token, revision=revision,
                                  allow_patterns=["manifest.json", f"{group}/*"], max_workers=8))

def image_keys_from_repo(token: str, repo_id: str = DEFAULT_REPO, revision: str = DEFAULT_REVISION):
    return PrivateImageDataset(token, repo_id, revision).image_keys()

def image_keys_from_folder(root: Path):
    return entry_keys(read_catalog(root / "manifest.json"))
