"""Run individual stages from the repository root. No implicit downloads."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
stages = {
    "test": ["tests/check.py", "inv_mopso/v3r_tests.py", "inv_mopso/v3r_isolation.py", "inv_mopso/v4_tests.py"],
    "prepare": ["scripts/prepare_data.py", "inv_mopso/v3r_run.py", "inv_mopso/v4_run.py"],
    "reference": ["inv_mopso/v3r_run.py run"],
    "reference-analysis": ["inv_mopso/v3r_verify.py", "inv_mopso/v3r_analyze.py"],
    "panel": ["inv_mopso/v4_run.py run"],
    "panel-analysis": ["inv_mopso/v4_analyze.py", "scripts/tables.py"],
    "figures": [f"inv_mopso/make_fig{i}_v4.py" for i in (2,3,4)],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args()
    for command in stages[args.stage]:
        print(command, flush=True)
        subprocess.run([sys.executable, "-u", *command.split()], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
