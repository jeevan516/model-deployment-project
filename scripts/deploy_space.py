"""Publish the live demo as a static Hugging Face Space (free tier; the model runs in the browser).

    uv run python -m src.prepare_model           # TRAIN_RANGES=1: model + range models
    uv run python -m src.demo_bundle             # demo data + models.bin from the real runs
    uv run python scripts/deploy_space.py --stage-only   # assemble build/space and stop (open it locally to test)
    uv run python scripts/deploy_space.py        # assemble and upload to <your HF user>/taxi-trip-time

Needs HF_TOKEN (write access) in .env or the environment; it is never printed. Only the page and
the files it reads are uploaded: no Python code, data files, notebooks, MLflow runs or .env.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.demo import WEB_FILES  # noqa: E402

STAGE = ROOT / "build" / "space"
PAGE_FILES = ["index.html", "style.css", "app.js", "model.js", "favicon.svg"]


def stage() -> Path:
    bundle = ROOT / "demo_bundle"
    missing = [f for f in WEB_FILES if not (bundle / f).exists()]
    if missing:
        raise SystemExit(f"demo_bundle is missing {missing}: run src.prepare_model (TRAIN_RANGES=1) and src.demo_bundle")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    (STAGE / "data").mkdir(parents=True)
    shutil.copy2(ROOT / "space" / "README.md", STAGE / "README.md")
    for f in PAGE_FILES:
        shutil.copy2(ROOT / "app" / "static" / f, STAGE / f)
    for f in WEB_FILES:
        shutil.copy2(bundle / f, STAGE / "data" / f)
    size = sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file()) / 1e6
    print(f"staged {STAGE} ({size:.1f} MB)")
    return STAGE


def upload(folder: Path, name: str, private: bool) -> str:
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(ROOT / ".env")
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set: add a write token to .env (HF_TOKEN=...)")
    api = HfApi(token=token)
    repo_id = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="static", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=folder,
                      commit_message="Deploy demo from model-deployment-project",
                      delete_patterns=["*.js", "*.css", "*.html", "data/**"])
    return f"https://huggingface.co/spaces/{repo_id}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="taxi-trip-time")
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--private", action="store_true", help="create the Space private (default public)")
    args = ap.parse_args()
    folder = stage()
    if not args.stage_only:
        print("uploaded:", upload(folder, args.name, args.private))


if __name__ == "__main__":
    main()
