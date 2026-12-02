# Beyond-Accuracy — Where Release Gates for Intelligent Decision-Support Systems Break

> Code, data and result files for *Where Release Gates for Intelligent Decision-Support Systems Break: A Simulation-Based Audit with a Real-Data Triage Case Study* (Tritham and Snae Namahoot, under review).

![License](https://img.shields.io/badge/license-MIT-blue) ![Python](https://img.shields.io/badge/python-3.11-blue)

## Overview

Rule-based release gates turn evaluation metrics into deployment verdicts, but the gates themselves are seldom tested. This repository contains the audit procedure the paper applies to such gates: input perturbation, five safety metrics (tier-stratified calibration, coverage–risk, harm-weighted loss, explanation stability, conformal coverage), conformal and Learn-then-Test certificates, an inspectable verdict rule base, and positive controls with known answers (a Bayes-optimal classifier and an uncalibrated network).

Two substrates are used:

- **Simulator.** A seeded scenario generator built on tier-level trajectory models (Sepsis, respiratory distress, cardiac event). Experiments run on 6,000-scenario cohorts; development seeds are 42–61 and confirmation seeds 142–161 (new cohorts and splits).
- **Real data.** 1,267 emergency visits from two hospitals (Moon et al., 2019, PLOS ONE 14(9):e0216972, S1 Appendix, CC BY 4.0), with the nurse-assigned KTAS level as a predictor. Twenty seeded splits (seeds 0–19).

## Key results

Each value is read from the committed file named in brackets.

- Covariate-shift-weighted conformal prediction held the 0.90 coverage target on the simulator (`results/shift_coverage.csv`).
- The Learn-then-Test certificate kept high-urgency false negatives at or below 5% in 937 of 1,000 unshifted resamples (`results/risk_control_validation.csv`: 63 violations), alerting on 89–97% of that stratum depending on the threshold grid (`results/risk_control_fine_grid.csv`, `results/risk_control.csv`).
- The Bayes-optimal classifier failed the harm gate in 0 of 20 development and 0 of 20 confirmation seeds (`results/gate_audit.csv`).
- The revised, non-compensatory rule rejected the uncalibrated network in all 40 seeds but passed the Bayes-optimal classifier in only 13 and 11 of 20 (`results/gate_audit.csv`).
- On the real data, the original rule approved 9 of 100 admission models and 58 of 100 severe-outcome models; the approved severe-outcome models missed 80% of urgent positives on average (`results/gate_audit.csv`).
- Trained at the first hospital and applied at the second, unweighted conformal coverage fell to 0.76–0.80 (`results/ktas_cross_site_summary.csv`).

## Repository structure

```
Beyond-Accuracy/
├── run_all.py              # seeded driver for the 501-scenario prototype (Supplementary S4)
├── scripts/                # one script per experiment, table and figure (see below)
├── src/basics_cdss/        # simulation and metrics package (cited in the paper as src/basics_cdss/...)
├── data/ktas_raw/          # Moon et al. (2019) S1/S2 Appendix, unmodified, CC BY 4.0
├── results/                # every result file behind the tables and figures
│   └── confirmation/       # confirmation seeds 142-161
├── figures/                # figure-drawing scripts
├── tests/                  # regression tests
├── docs/                   # PROTOCOL.md, REPRODUCTION.md, requirements-lock.txt
├── requirements.txt
└── setup.py
```

## Installation

```bash
git clone https://github.com/prof-chatchai/Beyond-Accuracy.git
cd Beyond-Accuracy
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r docs/requirements-lock.txt           # exact versions of the reported run
```

Set `PYTHONPATH=src` (or run `pip install -e .`) so that `basics_cdss` can be imported.

## Paper items and the scripts that produce them

| Paper item | Script(s) | Result file(s) |
|---|---|---|
| Prototype verdict (Supplementary S4; Conditional, G = 0.60) | `run_all.py` | `eval_results.json`, `governance_gates.csv`, `metrics_by_tier.csv` |
| Conformal coverage under shift (table and figure) | `scripts/shift_experiments.py`, `scripts/make_guarantee_figures.py` | `shift_coverage.csv` |
| Learn-then-Test certificate (table and figure) | `scripts/shift_experiments.py`, `scripts/make_guarantee_figures.py` | `risk_control*.csv` |
| Tier-conditional guarantees | `scripts/synthetic_robustness.py`, `scripts/make_synthetic_robustness_table.py` | `synthetic_tier_guarantees_table.tex` |
| Safety suite across model families | `scripts/model_sweep.py`, `scripts/family_significance.py` | `model_seed_*.csv`, `family_significance.csv` |
| Net benefit of the certified threshold | `scripts/model_sweep.py` | `certified_net_benefit.csv`, `net_benefit_interval.csv` |
| Operator stress, harm-weight sensitivity | `scripts/operator_stress.py` | `operator_stress_*.csv`, `harm_weight_sensitivity.csv` |
| Bayes-optimal control | `scripts/oracle_control.py` | `oracle_control*.csv` |
| Original and revised verdict rules | `scripts/safety_first_verdict.py`, `scripts/coverage_veto_operating.py` | `safety_first_verdict_*.csv`, `coverage_veto_operating.csv` |
| Confirmation seeds 142–161 | `scripts/confirm_revised_rule.py` | `results/confirmation/` |
| Reference-relative harm gate | `scripts/relative_harm_gate.py` | `relative_harm_gate.csv` |
| Real-data case study (table) | `scripts/ktas_case_study.py`, `scripts/make_ktas_table.py` | `ktas_*.csv`, `ktas_table.tex` |
| Effect of the nurse triage level | `scripts/ktas_nurse_predictor.py` | `ktas_nurse_predictor_seed.csv` |
| Cross-site transfer, robustness, baselines (Supplementary) | `scripts/ktas_external.py`, `scripts/ktas_robustness.py`, `scripts/ktas_baselines.py`, `scripts/make_ktas_external_table.py`, `scripts/make_robustness_table.py` | `ktas_cross_site_*.csv`, `ktas_external_table.tex`, `ktas_robustness_table.tex` |
| Release-gate audit (figure and table) | `scripts/make_gate_audit_figure.py` | `gate_audit.csv`, `figures_out/fig_gate_audit.pdf` |
| Controls on 100 further cohorts (additional check, not reported in the paper) | `scripts/gate_controls_extended.py` | `gate_controls_extended_*.csv` (not committed; written when run) |
| Prototype paired bootstrap | `scripts/prototype_paired_bootstrap.py` | `prototype_paired_bootstrap.json` |

All result paths are under `results/` unless stated otherwise.

## Reproducing the results

```bash
python run_all.py                      # prototype, seed 42, under a minute
python scripts/<experiment>.py         # each sweep takes minutes to tens of minutes
python scripts/compare_results.py <reference-results-dir> results   # compare a rerun with the committed files
python -m pytest -q tests              # regression tests
```

`tests/test_manuscript_values.py` holds every value printed in the paper's main tables and abstract and checks it against the committed result files (to half a unit in the last printed digit). It reads `results/` only and runs in seconds.

`docs/REPRODUCTION.md` records a full rerun of commit `bcdda35` from a clean clone (Python 3.11, versions in `docs/requirements-lock.txt`). The one stale file it found, `results/confirmation/safety_first_verdict_seed.csv`, was replaced by the rerun output in the next commit. Every other difference is in the occlusion explanation-stability values of the real-data random forest, at most 0.006, and no gate decision or verdict changes. Those committed values came from parallel tree prediction, whose summation order varied between runs. `scripts/ktas_case_study.py` now predicts single-threaded, so reruns agree with each other but may still differ from the committed values by that amount.

`docs/PROTOCOL.md` was written before the audit experiments were run. It records the two evaluation errors corrected in November 2026 (test-fold size in the coverage veto; cohort and split of the Bayes-optimal control). `tests/test_gate_audit.py` guards both corrections.

## Data

The simulator data are synthetic and regenerated from the code under fixed seeds. The real-data case study uses the de-identified emergency-department records published by Moon et al. (2019) as PLOS ONE supporting information under CC BY 4.0. The unmodified files are redistributed in `data/ktas_raw/` with attribution. No new data were collected.

## Citation

```bibtex
@article{tritham_release_gates,
  title  = {Where Release Gates for Intelligent Decision-Support Systems Break:
            A Simulation-Based Audit with a Real-Data Triage Case Study},
  author = {Tritham, Chatchai and Snae Namahoot, Chakkrit},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

Released under the MIT License (see `LICENSE`).

## Contact

**Chatchai Tritham** — Department of Computer Science and Information Technology, Faculty of Science, Naresuan University, Phitsanulok 65000, Thailand. Email: chatchait66@nu.ac.th · ORCID: 0000-0001-7899-228X
**Chakkrit Snae Namahoot** — same affiliation. Email: chakkrits@nu.ac.th · ORCID: 0000-0003-4660-4590

## Relationship to our other repositories

The package under `src/basics_cdss/` is shared infrastructure that also appears in our other clinical decision-support repositories. What belongs to this study is `run_all.py`, `scripts/`, `results/`, `tests/` and `docs/`. Modules under `src/basics_cdss/` that these scripts do not call are inherited from the shared package and play no part in the reported results.
