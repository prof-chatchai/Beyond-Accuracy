"""Admission outcome fitted without and with the nurse KTAS level as a predictor (same seeds and splits).

Writes results/ktas_nurse_predictor_seed.csv.  Usage: python scripts/ktas_nurse_predictor.py
"""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktas_case_study as kc  # noqa: E402

X, y, tiers, nurse = kc.load()
rows = []
for arm, M in (("without", X.drop(columns=["nurse_ktas"])), ("with", X)):
    for name in kc.FAMILIES:
        for s in range(kc.N_SEEDS):
            rows.append(dict(arm=arm, **kc.evaluate(name, s, M, y, tiers, nurse=nurse)))
        print("done", arm, name, flush=True)
pd.DataFrame(rows).to_csv(kc.OUT / "ktas_nurse_predictor_seed.csv", index=False)
