# FareCast test report

Generated 2026-11-24 14:34 on Python 3.11.18 (Linux aarch64) from `reports/junit.xml`.

## Summary

| Total | Passed | Failed | Skipped | Pass rate (executed) |
|---|---|---|---|---|
| 54 | 52 | 0 | 2 | 100.0% |

Acceptance criterion "all executed test cases pass" (docs/test_plan.md, section 5): **MET**.
Skipped acceptance tests need a real pipeline run (`dvc repro`) to have produced reports.

## Test cases

| ID | Suite | Test | Result | Seconds | Note |
|---|---|---|---|---|---|
| A01 | Acceptance | `test_a01_model_meets_accuracy_criteria` | skipped | 0.00 | metrics.json not found: run the pipeline (dvc repro) first |
| A02 | Acceptance | `test_a02_backend_latency` | passed | 0.39 |  |
| A03 | Acceptance | `test_a03_data_quality_gate` | skipped | 0.00 | data_quality.json not found: run the pipeline (dvc repro) first |
| B01 | Backend API | `test_b01_health` | passed | 0.01 |  |
| B02 | Backend API | `test_b02_zones_listed_without_unknown` | passed | 0.01 |  |
| B03 | Backend API | `test_b03_predict_returns_estimate_and_explanation` | passed | 0.01 |  |
| B04 | Backend API | `test_b04_predict_sends_local_time_to_model` | passed | 0.01 |  |
| B05 | Backend API | `test_b05_invalid_input_rejected[change0-pickup_zone_id]` | passed | 0.01 |  |
| B05 | Backend API | `test_b05_invalid_input_rejected[change1-passenger_count]` | passed | 0.01 |  |
| B05 | Backend API | `test_b05_invalid_input_rejected[change2-pickup_datetime]` | passed | 0.01 |  |
| B05 | Backend API | `test_b05_invalid_input_rejected[change3-pickup_datetime]` | passed | 0.01 |  |
| B06 | Backend API | `test_b06_model_down_gives_friendly_503` | passed | 0.01 |  |
| B07 | Backend API | `test_b07_feedback_updates_live_mae` | passed | 0.01 |  |
| B08 | Backend API | `test_b08_admin_endpoints_need_key` | passed | 0.01 |  |
| B09 | Backend API | `test_b09_job_queue_lifecycle` | passed | 0.02 |  |
| B10 | Backend API | `test_b10_drift_alert_queues_one_retrain` | passed | 0.01 |  |
| B11 | Backend API | `test_b11_rollback_swaps_versions` | passed | 0.01 |  |
| B12 | Backend API | `test_b12_pipeline_status_and_dag` | passed | 0.01 |  |
| B13 | Backend API | `test_b13_metrics_exposed_for_prometheus` | passed | 0.01 |  |
| B14 | Backend API | `test_b14_model_client_maps_failures` | passed | 0.00 |  |
| I01 | Integration | `test_i01_validate_rejects_bad_rows` | passed | 3.70 |  |
| I02 | Integration | `test_i02_schema_change_between_years_is_handled` | passed | 0.62 |  |
| I03 | Integration | `test_i03_missing_required_column_fails` | passed | 0.07 |  |
| I04 | Integration | `test_i04_featurize_builds_splits_and_artifacts` | passed | 3.50 |  |
| I05 | Integration | `test_i05_pyfunc_round_trip` | passed | 1.78 |  |
| I06 | Integration | `test_i06_signature_rejects_bad_columns` | passed | 0.00 |  |
| I07 | Integration | `test_i07_explain_param_respected` | passed | 0.01 |  |
| U01 | Unit | `test_u01_feature_columns_in_order` | passed | 0.01 |  |
| U02 | Unit | `test_u02_time_and_airport_features` | passed | 0.00 |  |
| U03 | Unit | `test_u03_unseen_pair_falls_back` | passed | 0.00 |  |
| U04 | Unit | `test_u04_timezone_aware_input_converted` | passed | 0.01 |  |
| U05 | Unit | `test_u05_missing_request_column_rejected` | passed | 0.00 |  |
| U06 | Unit | `test_u06_contributions_sum_to_prediction[PairMedianPredictor]` | passed | 0.01 |  |
| U06 | Unit | `test_u06_contributions_sum_to_prediction[RidgePredictor]` | passed | 0.02 |  |
| U07 | Unit | `test_u07_lightgbm_shap_additive` | passed | 0.01 |  |
| U08 | Unit | `test_u08_lightgbm_beats_baseline` | passed | 0.00 |  |
| U09 | Unit | `test_u09_unknown_candidate_rejected` | passed | 0.00 |  |
| U10 | Unit | `test_u10_output_contract` | passed | 0.01 |  |
| U11 | Unit | `test_u11_explanations_can_be_skipped` | passed | 0.01 |  |
| U12 | Unit | `test_u12_regression_metrics` | passed | 0.00 |  |
| U13 | Unit | `test_u13_psi_identical_is_zero` | passed | 0.00 |  |
| U14 | Unit | `test_u14_psi_detects_shift` | passed | 0.00 |  |
| U15 | Unit | `test_u15_set_incoming_month_keeps_comments` | passed | 0.00 |  |
| U16 | Unit | `test_u16_roll_train_window` | passed | 0.00 |  |
| U17 | Unit | `test_u17_invalid_month_rejected[2025-13]` | passed | 0.00 |  |
| U17 | Unit | `test_u17_invalid_month_rejected[2025/01]` | passed | 0.00 |  |
| U17 | Unit | `test_u17_invalid_month_rejected[25-01]` | passed | 0.00 |  |
| U17 | Unit | `test_u17_invalid_month_rejected[]` | passed | 0.00 |  |
| U18 | Unit | `test_u18_missing_param_has_clear_error` | passed | 0.00 |  |
| U19 | Unit | `test_u19_track_stage_records_success_and_failure` | passed | 0.00 |  |
| U20 | Unit | `test_u20_drift_baseline_follows_recency_weights` | passed | 0.00 |  |
| W01 | Unit (worker) | `test_w01_ingest_month_job` | passed | 0.00 |  |
| W02 | Unit (worker) | `test_w02_retrain_job_rolls_window` | passed | 0.00 |  |
| W03 | Unit (worker) | `test_w03_failed_repro_raises` | passed | 0.00 |  |
