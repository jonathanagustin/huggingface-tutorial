#!/usr/bin/env python
"""
Idempotent deploy helper for HF Spaces.

Creates (if missing), uploads, and requests hardware for mapped tutorial folders.
Requires HF_TOKEN in environment.
"""

import os
from pathlib import Path
from typing import Dict

from huggingface_hub import HfApi, upload_folder
from huggingface_hub.utils import HfHubHTTPError


OWNER = "jonathanagustin"
SPACE_FOLDERS: Dict[str, str] = {
    # Existing spaces
    "sentiment-explorer": "tutorials/01-sentiment-explorer",
    "image-detective": "tutorials/02-image-detective",
    "whisper-transcriber": "tutorials/03-whisper-transcriber",
    "vision-chat": "tutorials/04-vision-chat",
    "text-playground": "tutorials/05-text-playground",
    "instant-translator": "tutorials/06-instant-translator",
    # Newer spaces
    "model-arena": "tutorials/07-model-arena",
    "flux-artist": "tutorials/08-flux-artist",
    "voice-summarizer": "tutorials/09-voice-summarizer",
    "ai-council": "tutorials/10-ai-council",
}


def ensure_space(api: HfApi, name: str, folder: Path, token: str) -> None:
    repo_id = f"{OWNER}/{name}"
    print(f"\n=== {repo_id} ===")

    if not folder.exists():
        print(f"skip: folder not found -> {folder}")
        return

    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=False,
            exist_ok=True,
        )
        print("space ensured")
    except HfHubHTTPError as e:
        print(f"create error: {e}")
        return

    try:
        upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(folder),
            token=token,
            commit_message=f"Sync from deploy tool: {folder}",
        )
        print("folder uploaded")
    except Exception as e:  # noqa: BLE001
        print(f"upload error: {e}")
        return

    try:
        api.request_space_hardware(repo_id, "cpu-basic")
        print("hardware requested: cpu-basic")
    except Exception as e:  # noqa: BLE001
        print(f"hardware request error: {e}")


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN env var is required")

    api = HfApi(token=token)

    for name, folder in SPACE_FOLDERS.items():
        ensure_space(api, name, Path(folder), token)


if __name__ == "__main__":
    main()

