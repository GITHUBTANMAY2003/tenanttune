import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tenanttune import config


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"environment variable {name} is not set")
    return value


def pull(api: HfApi, repo_id: str, folder: Path) -> None:
    info = api.repo_info(repo_id, repo_type="dataset")
    if not info.siblings:
        print(f"{repo_id} is empty, nothing to pull")
        return
    api.snapshot_download(repo_id, repo_type="dataset", revision=info.sha, local_dir=folder)
    print(f"pulled {repo_id} to {folder}")


def push(api: HfApi, repo_id: str, folder: Path) -> None:
    api.upload_folder(
        repo_id=repo_id, repo_type="dataset", folder_path=folder, commit_message="sync workspace"
    )
    print(f"pushed {folder} to {repo_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pull", "push"))
    args = parser.parse_args()
    repo_id = require_env("TENANTTUNE_WORKSPACE_REPO")
    api = HfApi(token=require_env("HF_TOKEN"))
    command = pull if args.command == "pull" else push
    command(api, repo_id, config.home())


if __name__ == "__main__":
    main()
