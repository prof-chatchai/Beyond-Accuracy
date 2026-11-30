# Experiment protocol — written 2026-11-30, before any new result was produced

Code base: Beyond-Accuracy e915c15, fresh local clones. Repository scripts are not edited; the runner applies
only the changes listed here. Results for seeds 42–61 and KTAS seeds 0–19 had been seen when this was written,
so only block B is a test on unseen data (new simulator cohorts and splits). It uses the same generator.

## A. Corrections (seeds 42–61)
Two defects found by reading the code:
1. `safety_first_verdict.py` passes n_test = 1800 to the coverage veto for the trained families, whose test fold is 1500.
2. `oracle_control.py` reseeds the cohort per seed and splits 40/30/30; the family sweeps use a continuing
   random stream and 50/25/25. Only seed 42 shares a cohort.
Correction: oracle on the sweep cohorts with the 50/25/25 split; veto with n_test = 1500.

## B. Confirmation on new cohorts (seeds 142–161)
The cohort stream is reseeded once with RandomState(142) (the repository scripts otherwise reuse the
seed-42 stream whatever `--start` is). Run model_sweep, synthetic_robustness, operator_stress, aligned oracle,
then the revised rule exactly as corrected in A. No threshold is changed.
Criteria fixed now, for the revised rule on clean folds:
- B1: Bayes-optimal classifier receives Pass or Pass-with-conditions in >= 16 of 20 seeds.
- B2: uncalibrated MLP receives Fail in >= 19 of 20 seeds.
- B3: each well-calibrated family (LR, calibrated RF, raw RF, GB, SVM) fails in <= 8 of 20 seeds.

## C. Reference-relative harm gate (re-scoring only)
Replace L_harm <= 0.20 by L_harm <= kappa * L_ref, same seed and same threshold policy.
L_ref: Bayes-optimal classifier on the simulator (single 0.5 threshold); logistic regression on KTAS
(nurse-tier policy). kappa = 1.10 is primary; 1.05 and 1.25 are sensitivity values. The value is a choice,
not derived from data or literature. On KTAS the reference passes by construction.
Report approval rates and, among approvals, the high-tier miss rate.

## D. Nurse KTAS level as a predictor (KTAS admission outcome, seeds 0–19)
Same pipeline, families and splits; add the nurse level as one ordinal predictor.
Primary comparison, paired by seed: high-tier ECE, high-tier calibration intercept, nurse-policy miss rate
and AUROC. Report direction and size; no significance test, because the splits overlap.

All results are reported whatever their direction.

---

# Amendment E — written 2026-11-30, after blocks A–D, before block E was run

Author decision: the primary real-data analysis uses the nurse-assigned KTAS level as a predictor, because it is
recorded at triage. This was decided after seeing block D; the manuscript must say so, and must keep the
analysis without the nurse level as the originally specified one, reported for comparison.

Change: one line in `ktas_case_study.load()` adds `nurse_ktas` (ordinal 1–5). Nothing else changes: families,
seeds, splits, thresholds and gates are as before. All KTAS scripts are rerun (three outcomes, cross-site,
perturbation operators, robustness, deferral baseline, verdict re-scoring).

Note for the under-triage outcome: its label is defined from the nurse and expert levels, so the nurse level is
part of the label definition (not the whole of it). Results for that outcome must be read with this in mind.

All results are reported whatever their direction.
