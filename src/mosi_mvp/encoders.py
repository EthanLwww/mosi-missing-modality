"""Pinned English sentiment encoders. No data leave the local process."""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

WEIGHTS = {
    "sst": (
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "714eb0fa89d2f80546fda750413ed43d93601a13",
        "7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa",
        ["config.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"],
    ),
    "siebert": (
        "siebert/sentiment-roberta-large-english",
        "74cea614e245b0832c770ec9aa51bd58df965b9c",
        "805688de73481b1175b1e06f05a971144dceb7e0064b64a84b78a3685eb3209d",
        ["config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
         "merges.txt", "pytorch_model.bin"],
    ),
    "social": (
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7",
        "4d24a3e32a88ed1c4e5b789fc6644e2e767500554e954b27dccf52a8e762cbae",
        ["config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "pytorch_model.bin"],
    ),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, cache):
    import requests
    repo, revision, sha, files = WEIGHTS[name]
    directory = Path(cache) / revision
    directory.mkdir(parents=True, exist_ok=True)
    for filename in files:
        out = directory / filename
        weight = filename == files[-1]
        if out.is_file() and (not weight or digest(out) == sha):
            continue
        part = out.with_suffix(out.suffix + ".part")
        print(name, filename, flush=True)
        for attempt in range(5):
            start = part.stat().st_size if part.is_file() else 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            try:
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
                with requests.get(url, stream=True, headers=headers, timeout=(15, 60)) as response:
                    response.raise_for_status()
                    append = response.status_code == 206
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError("Unexpected byte range")
                    with part.open("ab" if append else "wb") as fp:
                        for chunk in response.iter_content(2**20):
                            fp.write(chunk)
                if weight and digest(part) != sha:
                    raise ValueError(f"Unverified model weight: {name}")
                part.replace(out)
                break
            except requests.RequestException as exc:
                if attempt == 4:
                    raise RuntimeError(f"Could not download {name}/{filename}") from exc
                time.sleep(2 ** attempt)
    return directory


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/raw/encoders")
    ap.add_argument("names", choices=list(WEIGHTS), nargs="+")
    args = ap.parse_args()
    for key in args.names:
        fetch(key, args.cache)
        print("verified:", key, flush=True)
