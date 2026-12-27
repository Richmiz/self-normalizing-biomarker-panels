"""Fast protocol checks with no source datasets."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inv_mopso"))
import v4_run as study
import v4_analyze as analysis
import numpy as np

sizes = [7, 4, 5, 3, 7, 5]
groups = {k: list(map(str, range(n))) for k, n in zip(study.ALL_REAL_DOMS, sizes, strict=True)}
jobs = list(study.jobs(groups, dict.fromkeys(groups, "test")))
assert len(jobs) == len(set(jobs)) == 154
assert sum(len(study.seeds(job)) for job in jobs) == 402
assert len(study.K16_ARMS) == 8
assert study.V4.BUDGET == 180 and study.V4.K_MAX == 16
assert len(study.SB.dataset_plan()) == 92
assert sum(job[0] == "synthetic" and job[2] == "logreg" for job in jobs) == 46
assert analysis.contrast(np.zeros(19))["p"] == 1.0
assert all(x not in study.DEV_DOMS for x in study.PROSPECTIVE_DOMS)
print("PASS: study counts, budgets, arms and zero-difference comparison")
