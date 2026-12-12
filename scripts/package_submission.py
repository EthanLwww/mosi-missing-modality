"""Package runnable sources, processed data and final evidence, with SHA256s."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "mosi_mvp_public.zip"
    files = [root / name for name in ("README.md", "pyproject.toml", "requirements-lock.txt", ".gitignore")]
    files.append(root / "data/processed/metadata.json")
    for name in ("src", "scripts", "tests", "results/mvp", "results/robust"):
        files.extend(p for p in (root / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and not any(part.endswith(".egg-info") for part in p.parts))
    files = sorted(set(files))
    manifest = {}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            relative = path.relative_to(root).as_posix()
            payload = path.read_bytes()
            manifest[relative] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            archive.writestr("mosi_mvp/" + relative, payload)
        archive.writestr("mosi_mvp/MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for relative, info in manifest.items():
            assert hashlib.sha256(archive.read("mosi_mvp/" + relative)).hexdigest() == info["sha256"]
    print(f"Verified {len(manifest)} files, {output.stat().st_size / 1e6:.1f} MB: {output}")


if __name__ == "__main__":
    main()
