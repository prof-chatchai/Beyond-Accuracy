"""Check every value reported in the paper against the committed result files.

Paper: "Where Release Gates for Intelligent Decision-Support Systems Break: A Simulation-Based
Audit with a Real-Data Triage Case Study" (EAAI submission, version of 2026-12-02).
Each expected value is copied from the paper as printed; the tolerance is half a unit in the
last printed digit, so a test fails only if the paper and the result file disagree.
The tests read results/ only and run in seconds.
Run: pytest tests/test_manuscript_values.py
"""
import json
from pathlib import Path

import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1] / "results"


def tol(digits):
    return 0.5 * 10 ** (-digits) + 1e-12


def csv(name):
    return pd.read_csv(R / name)


def check(value, printed, digits):
    assert abs(value - printed) <= tol(digits), f"{value} does not round to {printed}"


# ---------------------------------------------------------------- shift experiment (tab:shiftcov)

SHIFT_TABLE = {  # tilt: (coverage unweighted, oracle, estimated, set size unweighted, oracle, estimated)
    -3.0: (1.000, 1.000, 1.000, 1.00, 2.00, 2.00),
    -1.0: (0.991, 0.959, 0.953, 1.01, 1.48, 1.45),
    0.0: (0.902, 0.902, 0.911, 1.06, 1.06, 1.08),
    1.0: (0.917, 0.906, 0.914, 1.05, 1.03, 1.04),
    3.0: (0.985, 0.906, 0.924, 1.01, 0.91, 0.93),
}
ARMS = ["unweighted", "oracle_weighted", "estimated_weighted"]


@pytest.mark.parametrize("tilt", sorted(SHIFT_TABLE))
def test_shift_coverage_table(tilt):
    d = csv("shift_coverage.csv")
    for i, arm in enumerate(ARMS):
        row = d[(d.tilt == tilt) & (d.weighting == arm)].iloc[0]
        check(row.coverage, SHIFT_TABLE[tilt][i], 3)
        check(row.avg_set_size, SHIFT_TABLE[tilt][i + 3], 2)


def test_shift_design():
    d = csv("shift_coverage.csv")
    assert set(d.n_cal) == set(d.n_test) == {1800}
    assert set(d.seed) == {42} and set(d.alpha) == {0.1}
    assert d.tilt.nunique() == 9 and d.tilt.min() == -3 and d.tilt.max() == 3


def test_weighted_conformal_holds_target():
    d = csv("shift_coverage.csv")
    w = d[d.weighting != "unweighted"]
    assert (w.coverage.round(3) >= 0.90).all()


# ---------------------------------------------------------------- Learn-then-Test (tab:ltt and text)

LTT_TABLE = {  # lambda: (FNR cal, certified, alert rate high tier)
    0.05: (0.003, True, 0.968),
    0.10: (0.052, False, 0.787),
    0.20: (0.117, False, 0.614),
    0.30: (0.152, False, 0.555),
    0.50: (0.248, False, 0.437),
}


@pytest.mark.parametrize("lam", sorted(LTT_TABLE))
def test_ltt_table(lam):
    d = csv("risk_control.csv")
    row = d[(d["lambda"] - lam).abs() < 1e-9].iloc[0]
    fnr, cert, alert = LTT_TABLE[lam]
    check(row.empirical_fnr_cal, fnr, 3)
    assert bool(row.certified) is cert
    check(row.alert_rate_high_tier, alert, 3)
    assert row.n_cal_positives == 290 and row.alpha_risk == 0.05 and row.delta == 0.10


def test_ltt_p_value_of_certified_threshold():
    d = csv("risk_control.csv")
    assert d.loc[d["lambda"].sub(0.05).abs() < 1e-9, "p_value"].iloc[0] == pytest.approx(1.4e-5, abs=0.05e-5)


def test_ltt_resampling_abstract():
    v = csv("risk_control_validation.csv").iloc[0]
    assert v.n_deployments == 1000
    assert v.n_deployments - v.violations == 937          # "937 of 1,000 unshifted resamples"
    check(v.mean_alert_rate_high_tier * 100, 95.5, 1)    # "95.5% on average"


def test_alert_rate_range_abstract():
    # "alerting on 89-97% of that stratum, depending on the threshold grid"
    fine = csv("risk_control_fine_grid.csv")
    sel = fine[fine.selected.astype(str) == "True"].iloc[0]
    check(sel.alert_rate_high_tier * 100, 89, 0)
    coarse = csv("risk_control.csv")
    check(coarse.loc[coarse.certified.astype(str) == "True", "alert_rate_high_tier"].iloc[0] * 100, 97, 0)


def test_minimum_positives_for_certificate():
    # "falls below delta = 0.10 only for n >= 45 ... at alpha_risk = 0.05"
    assert 0.95 ** 45 < 0.10 <= 0.95 ** 44


# ---------------------------------------------------------------- model families (tab:families)

FAM_METRICS = ["accuracy", "ece_overall", "ece_high", "aurc_overall", "harm_loss", "fnr_high_at_0.5"]
FAMILIES = {  # model: mean of each metric, then its standard deviation
    "logistic_regression": ((0.872, 0.020, 0.041, 0.120, 0.763, 0.224), (0.009, 0.005, 0.008, 0.009, 0.051, 0.023)),
    "random_forest": ((0.873, 0.022, 0.043, 0.112, 0.765, 0.221), (0.009, 0.006, 0.010, 0.008, 0.058, 0.031)),
    "uncalibrated_forest": ((0.873, 0.022, 0.042, 0.115, 0.765, 0.225), (0.010, 0.005, 0.010, 0.009, 0.062, 0.030)),
    "gradient_boosting": ((0.869, 0.026, 0.045, 0.113, 0.786, 0.225), (0.010, 0.008, 0.012, 0.010, 0.060, 0.029)),
    "svm_rbf": ((0.873, 0.025, 0.045, 0.107, 0.761, 0.229), (0.010, 0.006, 0.012, 0.009, 0.056, 0.028)),
    "mlp": ((0.832, 0.139, 0.204, 0.149, 0.986, 0.253), (0.009, 0.009, 0.013, 0.008, 0.048, 0.029)),
    "mlp_calibrated": ((0.848, 0.058, 0.051, 0.166, 0.916, 0.256), (0.009, 0.012, 0.017, 0.012, 0.061, 0.025)),
}
EXTRA_FAMILIES = {
    "xgboost": ((0.870, 0.028, 0.049, 0.123, 0.782, 0.224), (0.009, 0.009, 0.014, 0.008, 0.059, 0.028)),
    "lightgbm": ((0.866, 0.044, 0.068, 0.134, 0.807, 0.231), (0.010, 0.008, 0.015, 0.009, 0.069, 0.032)),
}


@pytest.mark.parametrize("model", sorted(FAMILIES))
def test_family_table(model):
    s = csv("model_seed_summary.csv")
    s = s[s.model == model].set_index("metric")
    for metric, mean, sd in zip(FAM_METRICS, *FAMILIES[model]):
        assert s.loc[metric, "n_seeds"] == 20
        check(s.loc[metric, "mean"], mean, 3)
        check(s.loc[metric, "sd"], sd, 3)


@pytest.mark.parametrize("model", sorted(EXTRA_FAMILIES))
def test_family_table_extra_rows(model):
    s = csv("synthetic_robustness_summary.csv").set_index("model")
    for metric, mean, sd in zip(FAM_METRICS, *EXTRA_FAMILIES[model]):
        check(s.loc[model, f"{metric}_mean"], mean, 3)
        check(s.loc[model, f"{metric}_sd"], sd, 3)


# ---------------------------------------------------------------- net benefit (tab:nbinterval)

NET_BENEFIT = {  # model: mean delta, 2.5th and 97.5th percentile, seeds with a gain (threshold 0.20)
    "logistic_regression": (0.030, 0.014, 0.047, 20),
    "uncalibrated_forest": (0.023, 0.004, 0.043, 20),
    "random_forest": (0.022, 0.007, 0.039, 20),
    "gradient_boosting": (0.021, 0.004, 0.036, 20),
    "svm_rbf": (0.003, -0.001, 0.013, 16),
    "mlp_calibrated": (0.000, 0.000, 0.000, 0),
}


@pytest.mark.parametrize("model", sorted(NET_BENEFIT))
def test_net_benefit_table(model):
    n = csv("net_benefit_interval.csv")
    row = n[(n.model == model) & (n.threshold == "at_0.20")].iloc[0]
    mean, lo, hi, gains = NET_BENEFIT[model]
    check(row.delta_mean, mean, 3)
    check(row["delta_p2.5"], lo, 3)
    check(row["delta_p97.5"], hi, 3)
    assert row.seeds_with_gain == gains


def test_net_benefit_mlp_never_certified():
    c = csv("certified_net_benefit.csv")
    assert c[c.model == "mlp"].certified_lambda.isna().all()


# ---------------------------------------------------------------- revised rule (tab:revised)

DISPOSITIONS = {  # model: (pass, conditions, fail, V1, V2, V3), development seeds 42-61
    "bayes_oracle": (13, 0, 7, 0, 0, 7),
    "logistic_regression": (17, 0, 3, 1, 0, 3),
    "gradient_boosting": (16, 0, 4, 1, 0, 3),
    "svm_rbf": (16, 0, 4, 0, 0, 4),
    "mlp_calibrated": (15, 1, 4, 0, 0, 4),
    "uncalibrated_forest": (15, 0, 5, 0, 0, 5),
    "random_forest": (14, 0, 6, 1, 0, 5),
    "mlp": (0, 0, 20, 20, 20, 3),
}


@pytest.mark.parametrize("model", sorted(DISPOSITIONS))
def test_revised_rule_dispositions(model):
    s = csv("safety_first_verdict_summary.csv")
    row = s[(s.substrate == "simulator") & (s.operator == "clean") & (s.model == model)].iloc[0]
    exp = DISPOSITIONS[model]
    assert (row.Pass, row["Pass-with-conditions"], row.Fail) == exp[:3]
    d = csv("safety_first_verdict_seed.csv")
    flags = d[(d.substrate == "simulator") & (d.operator == "clean") & (d.model == model)]["flags"].fillna("")
    assert len(flags) == 20
    assert tuple(int(flags.str.contains(v).sum()) for v in ("V1", "V2", "V3")) == exp[3:]


# ---------------------------------------------------------------- gate audit (tab:gateaudit, fig:gateaudit, abstract)

GATE_AUDIT = {
    ("development", "harm gate passes optimal classifier"): 0,
    ("development", "equal-weight rule approves optimal classifier"): 9,
    ("development", "revised rule passes optimal classifier"): 13,
    ("development", "revised rule fails uncalibrated network"): 20,
    ("confirmation", "harm gate passes optimal classifier"): 0,
    ("confirmation", "equal-weight rule approves optimal classifier"): 9,
    ("confirmation", "revised rule passes optimal classifier"): 11,
    ("confirmation", "revised rule fails uncalibrated network"): 20,
    ("Admission", "approved fits"): 9,
    ("Severe disposition", "approved fits"): 58,
    ("Under-triage", "approved fits"): 55,
}
MISS_APPROVED = {"Admission": 0.02, "Severe disposition": 0.80, "Under-triage": 0.69}


@pytest.mark.parametrize("key", sorted(GATE_AUDIT))
def test_gate_audit_counts(key):
    g = csv("gate_audit.csv")
    row = g[(g.set == key[0]) & (g.check == key[1])].iloc[0]
    assert row["count"] == GATE_AUDIT[key]
    assert row.total == (100 if row.panel == "real" else 20)


@pytest.mark.parametrize("outcome", sorted(MISS_APPROVED))
def test_gate_audit_miss_rate_of_approved(outcome):
    g = csv("gate_audit.csv")
    check(g.loc[g.set == outcome, "mean_miss_approved"].iloc[0], MISS_APPROVED[outcome], 2)


def test_gate_audit_matches_its_sources():
    # the audit summary must agree with the per-seed verdict files it is built from
    for sub, n_pass in (("", 13), ("confirmation/", 11)):
        s = csv(f"{sub}safety_first_verdict_summary.csv")
        row = s[(s.substrate == "simulator") & (s.operator == "clean") & (s.model == "bayes_oracle")].iloc[0]
        assert row.Pass == n_pass
        mlp = s[(s.substrate == "simulator") & (s.operator == "clean") & (s.model == "mlp")].iloc[0]
        assert mlp.Fail == 20


# ---------------------------------------------------------------- real-data case study (tab:ktas, tab:nurse, abstract)

def test_real_data_cohort_sizes():
    k = csv("ktas_primary.csv").iloc[0]
    assert k.n_test == 317
    assert k.n_Low + k.n_Medium + k.n_High == 317
    assert k.n_High == 62                                 # "KTAS 1--2 test n = 62"
    seeds = csv("ktas_seed_metrics.csv")
    assert seeds.seed.nunique() == 20


def test_real_data_total_visits():
    c = csv("ktas_cohort.csv").set_index("tier")
    assert c.loc["All", "n"] == 1267
    assert c.loc[["Low", "Medium", "High"], "n"].sum() == 1267


NURSE = {  # model: AUROC, excess ECE (KTAS 1-2), miss rate, alert rate; without -> with
    "logistic_regression": ((0.769, 0.798), (0.045, 0.007), (0.143, 0.065), (0.748, 0.884)),
    "random_forest": ((0.778, 0.795), (0.043, 0.003), (0.094, 0.030), (0.779, 0.882)),
    "gradient_boosting": ((0.758, 0.787), (0.043, -0.007), (0.137, 0.056), (0.743, 0.869)),
    "mlp_calibrated": ((0.726, 0.755), (0.144, 0.095), (0.168, 0.110), (0.718, 0.796)),
    "deep_ensemble": ((0.774, 0.800), (0.065, 0.006), (0.096, 0.043), (0.795, 0.877)),
}
NURSE_COLS = ["auroc", "ece_excess_High", "fnr_high_nurse", "alert_rate_high_nurse"]


@pytest.mark.parametrize("model", sorted(NURSE))
def test_nurse_predictor_table(model):
    n = csv("ktas_nurse_predictor_seed.csv")
    m = n[n.model == model].groupby("arm")[NURSE_COLS].mean()
    for col, (without, with_) in zip(NURSE_COLS, NURSE[model]):
        check(m.loc["without", col], without, 3)
        check(m.loc["with", col], with_, 3)


def test_nurse_predictor_closes_calibration_gap_in_four_of_five():
    n = csv("ktas_nurse_predictor_seed.csv")
    m = n.groupby(["model", "arm"]).ece_excess_High.mean().unstack()
    assert int((m["with"] < 0.01).sum()) == 4


def test_cross_site_coverage_abstract():
    # "Transferred from the first to the second hospital, conformal coverage fell to 0.76-0.80"
    x = csv("ktas_cross_site_summary.csv")
    cov = x.loc[x.direction == "site1->site2", "cov_unweighted_mean"]
    assert round(cov.min(), 2) == 0.76 and round(cov.max(), 2) == 0.80
    assert (x.loc[x.direction == "site1->site2", "seeds_unweighted_below_090"] == 20).all()


# ---------------------------------------------------------------- prototype (verdict section, Supplementary S4)

def test_prototype_verdict_values():
    r = json.loads((R / "eval_results.json").read_text(encoding="utf-8"))
    text = json.dumps(r)
    for printed in ("0.163", "0.992", "0.223", "0.975"):
        assert any(abs(float(v) - float(printed)) <= tol(3)
                   for v in _numbers(r)), f"{printed} not in eval_results.json"
    assert "Conditional" in text


def _numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield obj


# ---------------------------------------------------------------- rule trace (tab:trace)

def test_rule_trace_table():
    k = csv("ktas_primary.csv").iloc[0]
    check(k.ece_High, 0.071, 3)
    check(k.aurc_High, 0.195, 3)
    check(k.harm_framework, 1.000, 3)
    check(k.harm_baseline, 1.054, 3)
    check(k.eta_occlusion, 0.966, 3)
    check(k.conformal_coverage, 0.912, 3)
    check(k.G, 0.80, 2)
    assert k.verdict == "Approve"
    assert k.ltt_n_cal_pos_high == 41 and str(k.ltt_certified) == "False"


# ---------------------------------------------------------------- structural conditions (prop:structural)

WEIGHTS = {"Low": 1, "Medium": 3, "High": 10}


def never_alert_loss(name):
    c = csv(name).set_index("tier")
    positives = {t: round(c.loc[t, "n"] * c.loc[t, "prevalence"]) for t in WEIGHTS}
    return positives, sum(WEIGHTS[t] * positives[t] for t in WEIGHTS) / c.loc["All", "n"]


def test_never_alert_loss_severe():
    # "positives fall 20/14/5 across the three tiers ... L(f0) = 0.195, below the 0.20 threshold"
    positives, loss = never_alert_loss("ktas_cohort_severe.csv")
    assert (positives["High"], positives["Medium"], positives["Low"]) == (20, 14, 5)
    check(loss, 0.195, 3)
    assert loss < 0.20


def test_never_alert_loss_undertriage():
    positives, loss = never_alert_loss("ktas_cohort_undertriage.csv")
    check(loss, 0.224, 3)
    assert loss > 0.20


def test_bayes_harm_above_threshold():
    o = pd.read_csv(R / "oracle_control_summary.csv", index_col=0)
    check(o.loc["bayes_harm", "mean"], 0.73, 2)
    assert o.loc["bayes_harm", "mean"] > 0.20


REAL_CI = {"Admission": (0.04, 0.16), "Severe disposition": (0.48, 0.68), "Under-triage": (0.45, 0.65)}


@pytest.mark.parametrize("outcome", sorted(REAL_CI))
def test_gate_audit_release_intervals(outcome):
    g = csv("gate_audit.csv")
    row = g[g.set == outcome].iloc[0]
    check(row.ci95_low, REAL_CI[outcome][0], 2)
    check(row.ci95_high, REAL_CI[outcome][1], 2)


def test_gate_audit_interval_example():
    g = csv("gate_audit.csv")
    row = g[(g.set == "development") & (g.check == "revised rule passes optimal classifier")].iloc[0]
    check(row.ci95_low, 0.41, 2)
    check(row.ci95_high, 0.85, 2)


# ---------------------------------------------------------------- tables included verbatim

@pytest.mark.parametrize("name", ["ktas_table.tex", "synthetic_tier_guarantees_table.tex",
                                  "ktas_external_table.tex", "ktas_robustness_table.tex"])
def test_included_tables_exist_and_are_nonempty(name):
    t = (R / name).read_text(encoding="utf-8")
    assert "\\begin{tabular" in t and t.count("\\\\") >= 3
