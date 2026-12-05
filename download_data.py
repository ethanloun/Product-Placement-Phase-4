"""Download the Phase 3 Kaggle dataset when Kaggle access is configured."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


DATASET = "atomicd/retail-store-inventory-and-demand-forecasting"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub
    except ImportError as error:
        raise SystemExit("Install requirements.txt first, including kagglehub.") from error

    downloaded = Path(kagglehub.dataset_download(DATASET))
    csv_files = sorted(downloaded.rglob("*.csv"))
    if not csv_files:
        raise SystemExit(f"Kaggle download completed but no CSV was found in {downloaded}")
    source = next((path for path in csv_files if "inventory" in path.name.lower()), csv_files[0])
    destination = output_dir / "retail_store_inventory.csv"
    shutil.copy2(source, destination)
    print(f"Copied {source.name} to {destination}")


if __name__ == "__main__":
    main()
