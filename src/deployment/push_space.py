import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo


def main():
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN is missing. Put it in .env or GitHub Secrets.")

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs.json")
    ap.add_argument("--space_dir", default="space", help="Folder containing Space files")
    ap.add_argument("--create_pr", action="store_true", help="Create PR instead of pushing to main")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    space_repo = cfg["space_repo"]
    space_dir = Path(args.space_dir)

    if not space_dir.exists():
        raise SystemExit(f"Space directory not found: {space_dir.resolve()}")

    api = HfApi(token=hf_token)
    
    # Ensure the Space exists with Docker SDK enabled before upload.
    create_repo(
        repo_id=space_repo,
        repo_type="space",
        exist_ok=True,
        space_sdk="docker",
    )

    # Push the Space folder contents in one commit.
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=space_repo,
        repo_type="space",
        commit_message="Update Space UI (Docker + Streamlit)",
        create_pr=args.create_pr,
        ignore_patterns=[
            ".env", "*.env", "__pycache__", "**/__pycache__/**", "*.pyc",
            ".DS_Store", ".ipynb_checkpoints"
        ],
    )

    print("Space updated:", f"https://huggingface.co/spaces/{space_repo}")
    if args.create_pr:
        print("PR created. Merge it in the Space repo → Pull Requests.")


if __name__ == "__main__":
    main()
