"""Summarize verified panel outputs, including the post hoc UC exclusion."""
import csv
from pathlib import Path
from statistics import mean

def export():
    dest = Path("results/panel")
    with (dest / "block_scores.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    tasks = ("blood_tb_tx", "mhd_ibd_16s", "mhd_crc_16s", "siamcat_uc_wgs")
    assert len(rows) == 154 * 9
    import numpy as np
    cache = Path("runs/inv_mopso_v4_prospective")
    with (dest / "verification.csv").open() as stream:
        audit = list(csv.DictReader(stream))
    with (dest / "table1.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["domain","cohorts","cases","controls","features","eligible"])
        for task in tasks:
            y = np.load(cache / f"{task}_y.npy")
            names = np.load(cache / f"{task}_names.npy")
            studies = [r for r in audit if r["domain"] == task and r["model"] == "hinge_ridge"]
            writer.writerow([task,len(studies),int(sum(y > 0)),int(sum(y < 0)),len(names),
                             mean(int(r["eligible"]) for r in studies)])
    keys = sorted({r["arm"] for r in rows})
    assert len(keys) == 9
    with (dest / "table2.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["model","arm","auroc","minimum","balanced_accuracy","accuracy","inputs","auroc_without_uc"])
        for model in ["hinge_ridge","logreg"]:
            for arm in keys:
                subset = [r for r in rows if r["domain"] in tasks and r["arm"] == arm and r["model"] == model]
                sensitivity = [r for r in subset if r["domain"] != tasks[-1]]
                assert len(subset) == 19 and len(sensitivity) == 16
                writer.writerow([model,arm,mean(float(r["auroc"]) for r in subset),
                                 min(float(r["auroc"]) for r in subset),
                                 *(mean(float(r[k]) for r in subset) for k in ("bal_acc","acc","k")),
                                 mean(float(r["auroc"]) for r in sensitivity)])
    with (dest / "comparisons.csv").open() as stream:
        selected = [r for r in csv.DictReader(stream) if r["benchmark"] == "signal" and r["model"] == "mixed"]
    assert len(selected) == 9
    with (dest / "table3.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)


if __name__ == "__main__":
    export()
