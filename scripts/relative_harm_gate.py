"""Re-score stored results with a reference-relative harm gate, L_harm <= kappa * L_ref.

L_ref: Bayes-optimal classifier on the simulator; logistic regression on the KTAS data (nurse-tier policy).
Writes results/relative_harm_gate.csv.  Usage: python scripts/relative_harm_gate.py
"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
OTHERS = ["gate_calibration_high_tier", "gate_coverage_risk_high_tier", "gate_conformal_coverage",
          "gate_explanation_stability"]
rows = []
for label, d in (("development", R), ("confirmation", R / "confirmation")):
    m = pd.read_csv(d / "synthetic_robustness_seed.csv").merge(
        pd.read_csv(d / "oracle_control.csv")[["seed", "harm_single_threshold"]], on="seed")
    for k in (1.05, 1.10, 1.25):
        p = m.harm_loss <= k * m.harm_single_threshold
        for model, g in p.groupby(m.model):
            rows.append(dict(substrate=f"simulator-{label}", model=model, kappa=k, fits=len(g), harm_pass=int(g.sum())))
for suffix, outcome in (("", "admission"), ("_severe", "severe"), ("_undertriage", "undertriage")):
    d = pd.read_csv(R / f"ktas_seed_metrics{suffix}.csv")
    ref = d[d.model == "logistic_regression"][["seed", "harm_nurse"]].rename(columns={"harm_nurse": "ref"})
    d = d.merge(ref, on="seed")
    for k in (1.05, 1.10, 1.25):
        gate = d.harm_nurse <= k * d.ref
        approved = (d[OTHERS].sum(axis=1) + gate.astype(int)) / 5 >= 0.8
        rows.append(dict(substrate=f"ktas-{outcome}", model="all", kappa=k, fits=len(d), harm_pass=int(gate.sum()),
                         approvals=int(approved.sum()), approvals_original=int((d.verdict == "Approve").sum()),
                         miss_rate_nurse_approved=float(d.fnr_high_nurse[approved].mean())))
pd.DataFrame(rows).to_csv(R / "relative_harm_gate.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
