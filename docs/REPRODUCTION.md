# Reproduction report
Commit `bcdda355f2d4cdb4027dbc73aecc00e72bc8300a`, Python 3.11.15, Windows-10-10.0.26200-SP0

{'IDENTICAL': 44, 'NUMERIC': 12, 'DIFFERENT': 9, 'MISSING': 0}

| File | Status | Max abs. diff | Detail |
|---|---|---|---|
| results/certified_net_benefit.csv | IDENTICAL | 0 |  |
| results/confirmation/certified_net_benefit.csv | IDENTICAL | 0 |  |
| results/confirmation/model_seed_metrics.csv | NUMERIC | 1.04e-16 |  |
| results/confirmation/model_seed_summary.csv | IDENTICAL | 0 |  |
| results/confirmation/operator_stress_seed.csv | NUMERIC | 1.11e-16 |  |
| results/confirmation/operator_stress_summary.csv | IDENTICAL | 0 |  |
| results/confirmation/oracle_control.csv | IDENTICAL | 0 |  |
| results/confirmation/oracle_control_summary.csv | IDENTICAL | 0 |  |
| results/confirmation/safety_first_verdict_seed.csv | DIFFERENT | 1 | verdict_old: 104 text cells; fnr_high_nurse: 152/2000 cells, max 1 |
| results/confirmation/safety_first_verdict_summary.csv | IDENTICAL | 0 |  |
| results/confirmation/synthetic_robustness_seed.csv | NUMERIC | 1.04e-16 |  |
| results/confirmation/synthetic_robustness_summary.csv | IDENTICAL | 0 |  |
| results/coverage_veto_operating.csv | IDENTICAL | 0 |  |
| results/eval_results.json | IDENTICAL | 0 |  |
| results/family_significance.csv | NUMERIC | 0 |  |
| results/governance_gates.csv | IDENTICAL | 0 |  |
| results/harm_by_tier.csv | IDENTICAL | 0 |  |
| results/harm_weight_sensitivity.csv | IDENTICAL | 0 |  |
| results/ktas_cohort.csv | IDENTICAL | 0 |  |
| results/ktas_cohort_severe.csv | IDENTICAL | 0 |  |
| results/ktas_cohort_undertriage.csv | IDENTICAL | 0 |  |
| results/ktas_cross_site_alerts_seed.csv | IDENTICAL | 0 |  |
| results/ktas_cross_site_alerts_summary.csv | IDENTICAL | 0 |  |
| results/ktas_cross_site_seed.csv | NUMERIC | 1.11e-16 |  |
| results/ktas_cross_site_summary.csv | NUMERIC | 0 |  |
| results/ktas_deferral_baseline_seed.csv | IDENTICAL | 0 |  |
| results/ktas_deferral_baseline_summary.csv | IDENTICAL | 0 |  |
| results/ktas_external_table.tex | IDENTICAL | 0 |  |
| results/ktas_extra_families_seed.csv | IDENTICAL | 0 |  |
| results/ktas_extra_families_summary.csv | IDENTICAL | 0 |  |
| results/ktas_harm_paired_test.csv | IDENTICAL | 0 |  |
| results/ktas_nurse_predictor_seed.csv | DIFFERENT | 0.00513 | eta_occlusion: 11/200 cells, max 0.005129 |
| results/ktas_operator_seed.csv | NUMERIC | 1.94e-16 |  |
| results/ktas_operator_summary.csv | IDENTICAL | 0 |  |
| results/ktas_primary.csv | NUMERIC | 9.71e-17 |  |
| results/ktas_robustness_seed.csv | IDENTICAL | 0 |  |
| results/ktas_robustness_summary.csv | IDENTICAL | 0 |  |
| results/ktas_robustness_table.tex | IDENTICAL | 0 |  |
| results/ktas_seed_metrics.csv | DIFFERENT | 0.00512 | eta_occlusion: 5/100 cells, max 0.005115 |
| results/ktas_seed_metrics_severe.csv | DIFFERENT | 0.00612 | eta_occlusion: 1/100 cells, max 0.006123 |
| results/ktas_seed_metrics_undertriage.csv | DIFFERENT | 0.00338 | eta_occlusion: 3/100 cells, max 0.003382 |
| results/ktas_summary.csv | DIFFERENT | 9.35e-05 | eta_occlusion_mean: 1/5 cells, max 9.349e-05; eta_occlusion_std: 1/5 cells, max 3.664e-05 |
| results/ktas_summary_severe.csv | DIFFERENT | 0.000306 | eta_occlusion_mean: 1/5 cells, max 0.0003061; eta_occlusion_std: 1/5 cells, max 0.0001631 |
| results/ktas_summary_undertriage.csv | DIFFERENT | 0.00047 | eta_occlusion_mean: 1/5 cells, max 0.0001008; eta_occlusion_std: 1/5 cells, max 0.00047 |
| results/ktas_table.tex | DIFFERENT |  | numbers in text differ |
| results/metrics_by_tier.csv | IDENTICAL | 0 |  |
| results/model_seed_metrics.csv | NUMERIC | 1.04e-16 |  |
| results/model_seed_summary.csv | IDENTICAL | 0 |  |
| results/net_benefit_interval.csv | IDENTICAL | 0 |  |
| results/operator_stress_seed.csv | NUMERIC | 1.11e-16 |  |
| results/operator_stress_summary.csv | IDENTICAL | 0 |  |
| results/oracle_control.csv | IDENTICAL | 0 |  |
| results/oracle_control_summary.csv | IDENTICAL | 0 |  |
| results/prototype_paired_bootstrap.json | IDENTICAL | 0 |  |
| results/relative_harm_gate.csv | IDENTICAL | 0 |  |
| results/risk_control.csv | IDENTICAL | 0 |  |
| results/risk_control_fine_grid.csv | IDENTICAL | 0 |  |
| results/risk_control_validation.csv | IDENTICAL | 0 |  |
| results/safety_first_verdict_seed.csv | IDENTICAL | 0 |  |
| results/safety_first_verdict_summary.csv | IDENTICAL | 0 |  |
| results/safety_metrics.csv | IDENTICAL | 0 |  |
| results/shift_coverage.csv | NUMERIC | 2.22e-16 |  |
| results/synthetic_robustness_seed.csv | NUMERIC | 1.04e-16 |  |
| results/synthetic_robustness_summary.csv | IDENTICAL | 0 |  |
| results/synthetic_tier_guarantees_table.tex | IDENTICAL | 0 |  |
