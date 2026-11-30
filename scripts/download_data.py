"""Download exactly the feature artifact cited by the course deck.

The official MMSA SHA256 is mandatory before any pickle is opened.
"""
from __future__ import annotations

import argparse
import hashlib
import time
import urllib.request
from pathlib import Path

EXPECTED_SHA256 = "d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9"
# The content hash pins the artifact even if the mirror's main branch moves.
URL_PATH = "/datasets/tamb2203579/CMU-MOSI/resolve/main/Processed/aligned_50.pkl"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/aligned_50.pkl"))
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and sha256(args.output) == EXPECTED_SHA256:
        print(f"Already verified: {args.output}")
        return
    part = args.output.with_suffix(".pkl.part")
    url = args.endpoint.rstrip("/") + URL_PATH
    print(f"Downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "mosi-course-mvp/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as f:
        total = int(response.headers.get("Content-Length", 0))
        downloaded, last = 0, time.monotonic()
        while chunk := response.read(4 * 1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            if time.monotonic() - last > 10:
                print(f"Downloaded {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
                last = time.monotonic()
    digest = sha256(part)
    if digest != EXPECTED_SHA256:
        raise ValueError(f"SHA256 mismatch: {digest}; refusing pickle deserialization")
    part.replace(args.output)
    print(f"Verified {args.output}: {digest}")


if __name__ == "__main__":
    main()
