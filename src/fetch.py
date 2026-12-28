"""Download required input files, or check integrity of user's copies."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = json.loads((ROOT / "inputs.json").read_text(encoding="utf8"))


def verify(file, entry):
    if file.stat().st_size != entry["bytes"]:
        raise ValueError(f"Incorrect length for file {file}")
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(
                f"Incorrect checksum for file {file}. Original file unchanged."
            )


def get(entry, root, offline):
    path = root / entry["path"]
    if path.exists():
        verify(path, entry)
        print(path, "OK")
        return
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        print("downloading", path, flush=True)
        req = urllib.request.Request(
            entry["url"], headers={"User-Agent": "bm25-replication/1.0"}
        )
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                with urllib.request.urlopen(req, timeout=180) as response:
                    shutil.copyfileobj(response, f, length=2**20)
            verify(tmp, entry)
            os.replace(tmp, path)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "group",
        nargs="+",
        choices=sorted({e["group"] for e in ITEMS} | {"all", "data", "models"}),
    )
    a = p.parse_args()
    for e in ITEMS:
        if set(a.group) & {"all", e["group"], e["path"].split("/")[0]}:
            get(e, a.root, a.verify_only)
