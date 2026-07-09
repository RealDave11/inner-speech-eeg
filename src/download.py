"""
Download one participant's data from OpenNeuro (ds003626).
Only fetches sub-01 to keep things light to start.

Usage:
    python src/download.py
"""

import subprocess
import sys
from pathlib import Path

DATASET = "ds003626"
PARTICIPANT = "sub-01"
TARGET = Path("data")


def main():
    TARGET.mkdir(exist_ok=True)

    print(f"Downloading {PARTICIPANT} from OpenNeuro dataset {DATASET}...")
    print(f"This will take a few minutes and use ~500 MB.\n")

    cmd = [
        "openneuro-py", "download",
        "--dataset", DATASET,
        "--include", f"{PARTICIPANT}/**",
        "--target-dir", str(TARGET),
    ]

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print("\nDownload failed. Make sure your environment is activated:")
        print("  source .venv/bin/activate")
        sys.exit(1)

    print(f"\nDone. Data saved to: {TARGET / DATASET / PARTICIPANT}")


if __name__ == "__main__":
    main()
