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


def crc_groups():
    """Reconstruct the audited sample set on the checksum-pinned metadata only."""
    source = ROOT / "data/Metadata.all.samples.tsv"
    cohorts = {"FengQ_2015", "HanniganGD_2018", "ThomasAM_2019_1",
               "ThomasAM_2019_2", "VogtmannE_2016", "YachidaS_2019",
               "YangY_2021c", "ZellerG_2014"}
    rows = []
    with source.open(encoding="utf8", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f, delimiter="\t")):
            name = r["Cohort"]
            if name not in cohorts or r["Condition"] not in {"CRC", "CTR"}:
                continue
            # Two Feng records excluded by the original metadata concordance audit.
            # Positions are zero-based, excluding the header.
            if idx in {6087, 6136}:
                if name != "FengQ_2015":
                    raise ValueError("Unexpected cohort order")
                continue
            block = "Thomas" if name.startswith("ThomasAM_") else name
            rows.append([r["Sample_ID"], name, r["Condition"], block])
    if len(rows) != 1175 or len({r[0] for r in rows}) != 1175:
        raise ValueError("Unexpected CRC sample set")
    target = ROOT / "data/audit/review.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".partial")
    with temp.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "cohort", "condition", "candidate_block"])
        writer.writerows(rows)
    if target.exists() and target.read_bytes() != temp.read_bytes():
        raise ValueError("Existing local CRC mapping differs")
    temp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for item in FILES:
        acquire(item, args.download)
    crc_groups()
    print("17 files verified. CRC development mapping ready.")
