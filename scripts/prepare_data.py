"""Acquire the pinned public inputs or verify an existing local copy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FILES = json.loads((ROOT / "configs/sources.json").read_text())


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]


def acquire(item, download):
    path = ROOT / item["path"]
    if path.exists() and not valid(path, item):
        raise ValueError(f"Unexpected local file, refusing to overwrite {path}")
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} missing. Use --download to fetch inputs.")
        path.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://zenodo.org/records/{item['record']}/files/{path.name}"
        tmp = path.with_name(path.name + ".partial")
        with urlopen(url, timeout=180) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
        if not valid(tmp, item):
            raise ValueError(f"Download integrity check failed for {path.name}")
        tmp.replace(path)
    print("Verified", path.name)
