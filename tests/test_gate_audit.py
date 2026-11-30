"""Regression tests for the release-gate audit code.

They guard the two evaluation errors found in November 2026 (a positive control scored on other cohorts
and splits than the families; a coverage veto run with the wrong test-fold size), the verdict rule, and
the determinism of the real-data explanation-stability measure.
Run: pytest tests/test_gate_audit.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src"), str(REPO / "scripts")]

import oracle_control as oc  # noqa: E402
import run_all  # noqa: E402
import safety_first_verdict as sv  # noqa: E402


def test_oracle_does_not_reseed_the_cohort_stream(monkeypatch):
    rng = np.random.RandomState(0)
    monkeypatch.setattr(run_all, "rng", rng)
    # one_seed sets the cohort size; restore it so later tests see the module as imported
    monkeypatch.setattr(run_all, "N_PER_TIER", run_all.N_PER_TIER)
    monkeypatch.setattr(run_all, "LAST_TRUE_PROB", list(run_all.LAST_TRUE_PROB))
    calls = []

    def fake_cohort():
        calls.append(run_all.rng)
        n = 600
        y = np.array([0, 1] * (n // 2))
        tiers = np.array(["Low", "Medium", "High"] * (n // 3))
        run_all.LAST_TRUE_PROB[:] = list(np.clip(0.2 + 0.6 * y, 0.01, 0.99))
        return np.zeros((n, 2)), y, np.array(["a", "b"]), tiers

    monkeypatch.setattr(run_all, "build_cohort", fake_cohort)
    oc.one_seed(43)
    oc.one_seed(44)
    assert calls[0] is rng and calls[1] is rng


def test_oracle_split_matches_family_sweeps():
    y = np.array([0, 1] * 3000)
    tr, cal, te = oc.split(y, 42)
    assert (len(tr), len(cal), len(te)) == (3000, 1500, 1500)
    src = (REPO / "scripts" / "model_sweep.py").read_text(encoding="utf-8")
    assert src.count("test_size=0.5") >= 2 and "test_size=0.6" not in src


def test_coverage_veto_fold_size_matches_split():
    assert sv.N_TEST_FAMILIES == len(oc.split(np.array([0, 1] * 3000), 0)[2])


def test_minimum_certifiable_sample():
    assert sv.N_MIN == math.ceil(math.log(0.10) / math.log(0.95)) == 45


def test_cp_lower_known_value():
    # one-sided 95% Clopper-Pearson lower bound for 900/1000
    assert sv.cp_lower(0.9, 1000) == pytest.approx(0.8826, abs=5e-4)
    assert sv.cp_lower(0.0, 50) == 0.0


@pytest.mark.parametrize("args, expected", [
    ((40, True, 0.05, 0.95, 1500), ("Insufficient", "n+<45")),
    ((None, False, 0.05, 0.95, 1500), ("Fail", "V1")),
    ((None, True, 0.20, 0.95, 1500), ("Fail", "V2")),
    ((None, True, 0.05, 0.80, 1500), ("Fail", "V3")),
    ((None, False, 0.20, 0.80, 1500), ("Fail", "V1+V2+V3")),
    ((None, True, 0.05, 0.95, 1500), ("Pass", "")),
])
def test_revised_rule(args, expected):
    assert sv.verdict(*args) == expected


def test_revised_rule_secondary_flags():
    assert sv.verdict(None, True, 0.05, 0.95, 1500, aurc_h=0.30) == ("Pass-with-conditions", "S-AURC")
    assert sv.verdict(None, True, 0.05, 0.95, 1500, eta=0.5) == ("Pass-with-conditions", "S-XAI")


def test_real_data_forest_is_single_threaded():
    import ktas_case_study as kc
    est = kc.FAMILIES["random_forest"](0).estimator
    assert est.n_jobs == 1


def test_occlusion_stability_is_deterministic():
    import ktas_case_study as kc
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=300) > 0).astype(int)
    m = kc.FAMILIES["random_forest"](0).fit(X[:200], y[:200])
    med = np.median(X[:200], axis=0)
    vals = {kc.stability(m, X[200:], med, 0) for _ in range(5)}
    assert len(vals) == 1
