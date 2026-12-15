"""Read one questionnaire image at a time from a private Hugging Face Dataset."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import time

from huggingface_hub import HfApi, snapshot_download


DEFAULT_REPO = "SelinaXiangqi/knowledge-to-social-navigation-assets"
IMAGE_NAME = re.compile(r"^(campus|hospital)/\1_\d{3}/(B0|C\d+_A\d+)\.png$")


class PrivateImageDataset:
    def __init__(self, token: str, repo_id: str = DEFAULT_REPO) -> None:
        if not token:
            raise ValueError("The private Dataset token is not configured.")
        self.token = token
        self.repo_id = repo_id

    def image_keys(self) -> tuple[tuple[str, str], ...]:
        paths = HfApi(token=self.token).list_repo_files(
            repo_id=self.repo_id, repo_type="dataset"
        )
        keys = []
        for path in paths:
            match = IMAGE_NAME.fullmatch(path)
            if match:
                category, group, image_name = path.split("/")
                keys.append((f"{category}/{group}", image_name.removesuffix(".png")))
        return tuple(sorted(keys, key=lambda item: (item[0], item[1] != "B0", item[1])))

    def file(self, group: str, image_id: str, suffix: str) -> Path:
        category, group_name = group.split("/", 1)
        image_path = f"{category}/{group_name}/{image_id}.png"
        if not IMAGE_NAME.fullmatch(image_path):
            raise ValueError("Invalid image selection.")
        if suffix not in {
            ".png", ".image_proposal.json", ".image_generation.json", ".yoloe_bbox.json",
            "_person_review.json", ".knowledge_claims.json", ".knowledge_instructions.json",
            "_human_orientation.json", "_human_pose.json", ".depth.json",
            "_depth.png",
        }:
            raise ValueError("Unsupported questionnaire file.")
        path = f"{category}/{group_name}/{image_id}{suffix}"
        root = _download_group(self.token, self.repo_id, group, int(time.monotonic() // 300))
        result = root / path
        if not result.is_file():
            raise FileNotFoundError(f"Study material is missing: {path}")
        return result


@lru_cache(maxsize=32)
def _download_group(token: str, repo: str, group: str, window: int) -> Path:
    return Path(snapshot_download(repo_id=repo, repo_type="dataset", token=token,
                                  allow_patterns=[f"{group}/*"], max_workers=8))


@lru_cache(maxsize=8)
def _image_keys_for_window(
    token: str, repo_id: str, window: int,
) -> tuple[tuple[str, str], ...]:
    return PrivateImageDataset(token, repo_id).image_keys()


def image_keys_from_repo(token: str, repo_id: str = DEFAULT_REPO) -> tuple[tuple[str, str], ...]:
    return _image_keys_for_window(token, repo_id, int(time.monotonic() // 300))


def image_keys_from_folder(root: Path) -> tuple[tuple[str, str], ...]:
    keys = []
    for image in root.glob("*/*/*.png"):
        path = image.relative_to(root).as_posix()
        if IMAGE_NAME.fullmatch(path):
            keys.append((image.parent.relative_to(root).as_posix(), image.stem))
    return tuple(sorted(keys, key=lambda item: (item[0], item[1] != "B0", item[1])))
