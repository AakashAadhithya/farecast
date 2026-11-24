# FareCast test report

Generated 2026-11-25 01:13 on Python 3.11.18 (Linux aarch64) from `reports/junit.xml`.

## Summary

| Total | Passed | Failed | Skipped | Pass rate (executed) |
|---|---|---|---|---|
| 97 | 97 | 0 | 0 | 100.0% |

Acceptance criterion "all executed test cases pass" (docs/test_plan.md, section 5): **MET**.
Skipped acceptance tests need a real pipeline run (`dvc repro`) to have produced reports.

## Test cases

| ID | Suite | Test | Result | Seconds | Note |
|---|---|---|---|---|---|
| A01 | Acceptance | `test_a01_model_meets_accuracy_criteria` | passed | 0.00 |  |
| A02 | Acceptance | `test_a02_backend_latency` | passed | 0.42 |  |
| A03 | Acceptance | `test_a03_data_quality_gate` | passed | 0.00 |  |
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
| B10 | Backend API | `test_b10_drift_alert_queues_one_retrain` | passed | 0.02 |  |
| B11 | Backend API | `test_b11_rollback_swaps_versions` | passed | 0.01 |  |
| B12 | Backend API | `test_b12_pipeline_status_and_dag` | passed | 0.01 |  |
| B13 | Backend API | `test_b13_metrics_exposed_for_prometheus` | passed | 0.01 |  |
| B14 | Backend API | `test_b14_model_client_maps_failures` | passed | 0.00 |  |
| B15 | Backend API | `test_b15_version_comes_from_the_answering_run` | passed | 0.01 |  |
| B16 | Backend API | `test_b16_registry_run_lookup_is_cached` | passed | 0.00 |  |
| B17 | Backend API | `test_b17_metrics_server_on_separate_port` | passed | 0.01 |  |
| B18 | Backend API | `test_b18_stale_gauge_labels_are_removed` | passed | 0.01 |  |
| B19 | Backend API | `test_b19_data_docs_served_when_built` | passed | 0.01 |  |
| B20 | Backend API | `test_b20_importing_the_app_creates_no_files` | passed | 0.20 |  |
| F01 | Other | `test_f01_estimator_lists_zones_and_asks_for_both_areas` | passed | 0.19 |  |
| F02 | Other | `test_f02_estimate_end_to_end` | passed | 0.14 |  |
| F03 | Other | `test_f03_api_errors_are_explained` | passed | 0.18 |  |
| F04 | Other | `test_f04_feedback_form` | passed | 0.15 |  |
| F05 | Other | `test_f05_console_shows_dag_quality_and_drift` | passed | 0.14 |  |
| F06 | Other | `test_f06_console_actions_need_the_operator_key` | passed | 0.21 |  |
| F07 | Other | `test_f07_manual_page_shows_the_user_manual` | passed | 0.11 |  |
| F08 | Other | `test_f08_navigation_opens_the_estimator_first` | passed | 0.12 |  |
| F09 | Other | `test_f09_api_client_headers_and_error_messages` | passed | 0.00 |  |
| F10 | Other | `test_f10_dag_dot_colours_and_labels` | passed | 0.00 |  |
| F11 | Other | `test_f11_console_links_grafana_when_served_over_https` | passed | 0.26 |  |
| I01 | Integration | `test_i01_validate_rejects_bad_rows` | passed | 5.06 |  |
| I02 | Integration | `test_i02_schema_change_between_years_is_handled` | passed | 0.58 |  |
| I03 | Integration | `test_i03_missing_required_column_fails` | passed | 0.03 |  |
| I04 | Integration | `test_i04_featurize_builds_splits_and_artifacts` | passed | 3.52 |  |
| I05 | Integration | `test_i05_pyfunc_round_trip` | passed | 1.72 |  |
| I06 | Integration | `test_i06_signature_rejects_bad_columns` | passed | 0.00 |  |
| I07 | Integration | `test_i07_explain_param_respected` | passed | 0.01 |  |
| I08 | Integration | `test_i08_flex_fare_out_of_scope_and_duplicates_removed` | passed | 1.02 |  |
| I09 | Integration | `test_i09_expectations_checkpoint_and_data_docs` | passed | 2.06 |  |
| M01 | Other | `test_m01_smoke_test_passes` | passed | 0.00 |  |
| M02 | Other | `test_m02_smoke_test_failures[response0-is not v5's run]` | passed | 0.00 |  |
| M02 | Other | `test_m02_smoke_test_failures[response1-outside]` | passed | 0.00 |  |
| M02 | Other | `test_m02_smoke_test_failures[response2-HTTP 500]` | passed | 0.00 |  |
| M02 | Other | `test_m02_smoke_test_failures[response3-malformed]` | passed | 0.00 |  |
| M03 | Other | `test_m03_slow_answer_fails` | passed | 0.00 |  |
| M04 | Other | `test_m04_failed_smoke_test_rolls_back` | passed | 0.00 |  |
| M05 | Other | `test_m05_passing_deploy_and_first_start_never_roll_back` | passed | 0.00 |  |
| U01 | Unit | `test_u01_feature_columns_in_order` | passed | 0.01 |  |
| U02 | Unit | `test_u02_time_and_airport_features` | passed | 0.01 |  |
| U03 | Unit | `test_u03_unseen_pair_falls_back` | passed | 0.01 |  |
| U04 | Unit | `test_u04_timezone_aware_input_converted` | passed | 0.01 |  |
| U05 | Unit | `test_u05_missing_request_column_rejected` | passed | 0.00 |  |
| U06 | Unit | `test_u06_contributions_sum_to_prediction[PairMedianPredictor]` | passed | 0.01 |  |
| U06 | Unit | `test_u06_contributions_sum_to_prediction[RidgePredictor]` | passed | 0.13 |  |
| U07 | Unit | `test_u07_lightgbm_shap_additive` | passed | 0.01 |  |
| U08 | Unit | `test_u08_lightgbm_beats_baseline` | passed | 0.00 |  |
| U09 | Unit | `test_u09_unknown_candidate_rejected` | passed | 0.00 |  |
| U10 | Unit | `test_u10_output_contract` | passed | 0.01 |  |
| U11 | Unit | `test_u11_explanations_can_be_skipped` | passed | 0.01 |  |
| U12 | Unit | `test_u12_regression_metrics` | passed | 0.00 |  |
| U13 | Unit | `test_u13_psi_identical_is_zero` | passed | 0.00 |  |
| U14 | Unit | `test_u14_psi_detects_shift` | passed | 0.00 |  |
| U18 | Unit | `test_u18_missing_param_has_clear_error` | passed | 0.00 |  |
| U19 | Unit | `test_u19_track_stage_records_success_and_failure` | passed | 0.00 |  |
| U20 | Unit | `test_u20_drift_baseline_follows_recency_weights` | passed | 0.00 |  |
| U21 | Unit | `test_u21_challenger_alias_must_match_trained_version` | passed | 0.00 |  |
| U22 | Unit | `test_u22_better_challenger_is_promoted` | passed | 0.00 |  |
| U23 | Unit | `test_u23_worse_challenger_keeps_its_alias` | passed | 0.00 |  |
| U24 | Unit | `test_u24_drift_preview_noise_reference` | passed | 0.03 |  |
| U25 | Unit | `test_u25_environment_files_match_requirements` | passed | 0.01 |  |
| U26 | Unit | `test_u26_autolog_switch` | passed | 0.00 |  |
| U27 | Unit | `test_u27_params_layout_survives_dvc_exp_run` | passed | 0.00 |  |
| U28 | Unit | `test_u28_drift_scores_the_champion_with_its_own_test_mae` | passed | 0.00 |  |
| U29 | Unit | `test_u29_no_champion_falls_back_to_the_local_model` | passed | 0.00 |  |
| U30 | Unit | `test_u30_registry_outage_is_an_error_not_a_fallback` | passed | 0.00 |  |
| W01 | Unit (worker) | `test_w01_ingest_month_is_an_experiment` | passed | 0.00 |  |
| W02 | Unit (worker) | `test_w02_new_month_is_added_to_available_months` | passed | 0.00 |  |
| W03 | Unit (worker) | `test_w03_retrain_rolls_the_window` | passed | 0.00 |  |
| W04 | Unit (worker) | `test_w04_run_pipeline_and_git` | passed | 0.01 |  |
| W05 | Unit (worker) | `test_w05_failures` | passed | 0.00 |  |
| W06 | Unit (worker) | `test_w06_invalid_month_rejected[2025-13]` | passed | 0.00 |  |
| W06 | Unit (worker) | `test_w06_invalid_month_rejected[2025/01]` | passed | 0.00 |  |
| W06 | Unit (worker) | `test_w06_invalid_month_rejected[25-01]` | passed | 0.00 |  |
| W06 | Unit (worker) | `test_w06_invalid_month_rejected[None]` | passed | 0.00 |  |
| W06 | Unit (worker) | `test_w06_invalid_month_rejected[]` | passed | 0.00 |  |
| W07 | Unit (worker) | `test_w07_detached_head_refused` | passed | 0.01 |  |
| W08 | Unit (worker) | `test_w08_uncommitted_params_refused_and_kept` | passed | 0.01 |  |
| W09 | Unit (worker) | `test_w09_failed_job_restores_files_and_branch` | passed | 0.02 |  |
| W10 | Unit (worker) | `test_w10_orphaned_running_jobs_marked_failed` | passed | 0.00 |  |
| W11 | Unit (worker) | `test_w11_worker_clears_orphans_before_its_first_claim` | passed | 0.00 |  |
