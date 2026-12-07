"""Pre-download the SegFormer weights so the first prediction is instant.

Usage:  python scripts/download_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.segmentation.engine import MODEL_ID, load_model  # noqa: E402


def main() -> None:
    print(f"Downloading and loading {MODEL_ID} ...")
    load_model()
    print("Model is downloaded and cached in the Hugging Face cache.")


if __name__ == "__main__":
    main()
