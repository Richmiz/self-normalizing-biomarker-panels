"""Exercise all selectors on one simulated dataset without writing predictions."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inv_mopso"))
import v4_run as study


def run(index=0):
    if not 0 <= index < 92:
        raise ValueError("Dataset index must be 0 through 91")
    _, scenario, replicate, _ = study.SB.dataset_plan()[index]
    model = study.MODELS[replicate % 2]
    job = ("synthetic", str(index), model, "synth_sn", 50000 + index)
    prep, target = study.prepare(job)
    result = study.run_one_seed(prep, target, job[4], 0)
    assert set(result["arms"]) == set(study.ALL_ARMS)
    assert all(4 <= result["arms"][key]["k"] <= 16 for key in study.K16_ARMS)
    print(f"{scenario}, replicate {replicate}, {model}")
    print(f"{'Method':24}  Inputs   AUROC")
    for name, row in result["arms"].items():
        print(f"{name:24}  {row['k']:6d}   {row['auroc']:.4f}")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
