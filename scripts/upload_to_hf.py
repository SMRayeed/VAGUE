"""Upload the VAGUE data folder to a Hugging Face dataset repository.

    pip install -U huggingface_hub
    huggingface-cli login
    python scripts/upload_to_hf.py --repo <user-or-org>/VAGUE --folder /path/to/vague_data

The folder is uploaded as it is, with hf/README.md as the dataset card. The
repository is created private; make it public from its settings page at release.
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="dataset repository id, e.g. my-org/VAGUE")
    ap.add_argument("--folder", required=True, help="local folder that holds the data files")
    ap.add_argument("--card", default=str(Path(__file__).resolve().parents[1] / "hf" / "README.md"))
    ap.add_argument("--public", action="store_true", help="create the repository public instead of private")
    ap.add_argument("--message", default="Add VAGUE data")
    args = ap.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"not a folder: {folder}")
    card = Path(args.card)
    if card.is_file() and not (folder / "README.md").exists():
        shutil.copy(card, folder / "README.md")

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=str(folder),
        commit_message=args.message,
        ignore_patterns=["*.pt", "*.bin", "*.safetensors", "__pycache__/*", "*.log", "*.out", ".git/*"],
    )
    print(f"uploaded {folder} to https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
