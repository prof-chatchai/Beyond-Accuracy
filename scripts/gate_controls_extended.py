"""Positive and negative controls of the release gates on 100 further cohorts, with exact intervals.

Seeds 1000-1099; the cohort stream is reseeded once with the first seed. Per seed: the Bayes-optimal
classifier (positive control) and the uncalibrated perceptron (negative control) are scored on the same
cohort and 50/25/25 split as the family sweeps. The revised rule uses a tier-wise Learn-then-Test
certificate at delta/3, as for the trained families; the oracle is also scored at delta, as in
oracle_control.py. This analysis was added after the development and confirmation results were known
and is reported as a precision check, not as a confirmation.
Writes results/gate_controls_extended_seed.csv and results/gate_controls_extended_summary.csv.
Usage: python scripts/gate_controls_extended.py [--start 1000] [--seeds 100]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src"), str(REPO / "scripts")]
import model_sweep as ms  # noqa: E402
import oracle_control as oc  # noqa: E402
import run_all  # noqa: E402
import safety_first_verdict as sv  # noqa: E402
from basics_cdss.metrics.calibration import expected_calibration_error  # noqa: E402
from basics_cdss.metrics.risk_control import fnr_at_threshold, learn_then_test  # noqa: E402


def ltt(y_cal, p_cal, mask, delta):
    npos = int((y_cal[mask] == 1).sum())
    res = learn_then_test(oc.LAMBDAS, lambda lam: fnr_at_threshold(y_cal, p_cal, lam, mask),
                          n_cal=npos, alpha_risk=oc.ALPHA_RISK, delta=delta)
    return res.lambda_hat is not None


def scores(name, seed, y, tiers, p_cal, p, tr, cal, te):
    yc, yt = y[cal], y[te]
    hi = tiers[te] == "High"
    mc = tiers[cal] == "High"
    cov, _ = oc.conformal(p_cal, yc, p, yt)
    ece_h = float(expected_calibration_error(yt[hi], p[hi], oc.N_BINS))
    aurc_h = oc.aurc(yt[hi], p[hi])
    cert3 = ltt(yc, p_cal, mc, oc.DELTA / 3)
    v3, f3 = sv.verdict(None, cert3, ece_h, cov, len(te), aurc_h)
    return {f"{name}_ece_high": ece_h, f"{name}_coverage": cov, f"{name}_aurc_high": aurc_h,
            f"{name}_cert_delta3": cert3, f"{name}_revised_delta3": v3, f"{name}_flags_delta3": f3}


def cp(k, n, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=100)
    a = ap.parse_args()
    run_all.N_PER_TIER = oc.N_PER_TIER
    run_all.rng = np.random.RandomState(a.start)
    rows = []
    for seed in range(a.start, a.start + a.seeds):
        X, y, _, tiers = run_all.build_cohort()
        tiers = np.asarray(tiers)
        p_true = np.array(run_all.LAST_TRUE_PROB)
        tr, cal, te = oc.split(y, seed)
        o = oc.score(seed, y, tiers, p_true)
        r = {"seed": seed, "oracle_harm_gate": bool(o["gate_harm_weighted_loss"]),
             "oracle_equal_weight": o["verdict_xai_assumed_pass"]}
        v, f = sv.verdict(None, o["ltt_certified"], o["ece_high"], o["conformal_coverage"], int(o["n_test"]),
                          o["aurc_high"])
        r.update(oracle_revised_delta=v, oracle_flags_delta=f)
        r.update(scores("oracle", seed, y, tiers, p_true[cal], p_true[te], tr, cal, te))
        m = ms.FAMILIES["mlp"](seed).fit(X[tr], y[tr])
        r.update(scores("mlp", seed, y, tiers, m.predict_proba(X[cal])[:, 1], m.predict_proba(X[te])[:, 1],
                        tr, cal, te))
        rows.append(r)
        print(f"[seed {seed}] done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(REPO / "results" / "gate_controls_extended_seed.csv", index=False)
    passed = ("Pass", "Pass-with-conditions")
    checks = [("harm gate passes optimal classifier", d.oracle_harm_gate),
              ("equal-weight rule approves optimal classifier", d.oracle_equal_weight == "Approve"),
              ("revised rule passes optimal classifier (certificate at delta)", d.oracle_revised_delta.isin(passed)),
              ("revised rule passes optimal classifier (certificate at delta/3)",
               d.oracle_revised_delta3.isin(passed)),
              ("revised rule fails uncalibrated network", d.mlp_revised_delta3 == "Fail")]
    out = []
    for name, hit in checks:
        k, n = int(hit.sum()), len(hit)
        lo, hi = cp(k, n)
        out.append(dict(check=name, count=k, total=n, rate=k / n, ci95_low=lo, ci95_high=hi))
    s = pd.DataFrame(out)
    s.to_csv(REPO / "results" / "gate_controls_extended_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
