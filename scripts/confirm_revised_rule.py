"""Confirmation of the revised verdict rule on new cohorts and splits (default seeds 142-161).

The cohort stream is reseeded once with the first seed.  The sweeps run in a temporary copy of the
repository so that the development results are not overwritten.  Outputs go to results/confirmation/.
Protocol: docs/PROTOCOL.md.  Usage: python scripts/confirm_revised_rule.py [--start 142]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "confirmation"
FILES = ["oracle_control.csv", "oracle_control_summary.csv", "model_seed_metrics.csv", "model_seed_summary.csv",
         "certified_net_benefit.csv", "synthetic_robustness_seed.csv", "synthetic_robustness_summary.csv",
         "operator_stress_seed.csv", "operator_stress_summary.csv", "safety_first_verdict_seed.csv",
         "safety_first_verdict_summary.csv"]
CHILD = (
    "import sys, runpy, numpy as np; sys.path[:0] = ['.', 'src', 'scripts']; import run_all; "
    "run_all.rng = np.random.RandomState(int(sys.argv[2])); script = sys.argv[1]; "
    "sys.argv = [script, '--seeds', '20', '--start', sys.argv[2]]; runpy.run_path(script, run_name='__main__')"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=142)
    start = str(ap.parse_args().start)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(REPO, work, ignore=shutil.ignore_patterns(".git", "confirmation"))
        env = dict(os.environ, PYTHONPATH=str(work / "src"))
        for s in ("oracle_control", "model_sweep", "synthetic_robustness", "operator_stress"):
            subprocess.run([sys.executable, "-c", CHILD, f"scripts/{s}.py", start], cwd=work, env=env, check=True)
        subprocess.run([sys.executable, "scripts/safety_first_verdict.py"], cwd=work, env=env, check=True)
        OUT.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copy2(work / "results" / f, OUT / f)


if __name__ == "__main__":
    main()
