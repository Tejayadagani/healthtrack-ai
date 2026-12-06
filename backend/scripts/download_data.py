"""Download the Kaggle symptom-disease dataset into backend/data/raw/."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

DATASET_SLUG = "kaushil268/disease-prediction-using-machine-learning"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_SLUG}"
REQUIRED_FILES = ("Training.csv", "Testing.csv")
BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw"


def has_kaggle_credentials() -> bool:
    """Return True if Kaggle API credentials exist in standard locations or env."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        return True
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
    return bool(os.getenv("KAGGLE_API_TOKEN"))


def print_manual_instructions(target_dir: Path) -> None:
    """Print clear manual download instructions when Kaggle credentials are absent."""
    print(
        "\nKaggle credentials were not found.\n"
        "To download the dataset manually:\n"
        f"  1. Visit {DATASET_URL}\n"
        "  2. Download Training.csv and Testing.csv\n"
        f"  3. Place both files in: {target_dir}\n"
        "\nAlternatively, configure ~/.kaggle/kaggle.json (or KAGGLE_USERNAME + KAGGLE_KEY)\n"
        "or pass --public to attempt an unauthenticated kagglehub download.\n"
    )


def download_with_kagglehub(target_dir: Path) -> None:
    """Download dataset via kagglehub and copy required CSVs into target_dir."""
    import kagglehub  # lazy import so script works without kagglehub for manual checks

    target_dir.mkdir(parents=True, exist_ok=True)
    cached_path = Path(kagglehub.dataset_download(DATASET_SLUG))

    for filename in REQUIRED_FILES:
        src = cached_path / filename
        if not src.is_file():
            raise FileNotFoundError(f"Expected {filename} inside downloaded path {cached_path}")
        shutil.copy2(src, target_dir / filename)
        print(f"Saved {target_dir / filename}")


def main() -> int:
    """Entrypoint for downloading raw Kaggle dataset files."""
    parser = argparse.ArgumentParser(description="Download Kaggle symptom-disease dataset.")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Attempt public kagglehub download even when local Kaggle credentials are absent.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if all((RAW_DIR / f).is_file() for f in REQUIRED_FILES):
        print(f"Raw dataset files already present in {RAW_DIR}")
        return 0

    if not has_kaggle_credentials() and not args.public:
        print_manual_instructions(RAW_DIR)
        return 1

    download_with_kagglehub(RAW_DIR)
    print("Dataset download complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
