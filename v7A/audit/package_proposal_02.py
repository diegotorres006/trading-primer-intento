"""Package/verify proposal documents only. No data preparation, fitting or diagnostics."""
from datetime import datetime, timezone
from pathlib import Path
import difflib
import hashlib
import json
import re

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
CURRENT = BASE / "FROZEN_PROTOCOL_V7A.md"
PREVIOUS = BASE / "revisions/V7A-PROPOSAL-01/FROZEN_PROTOCOL_V7A.md"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def section(doc, number):
    return re.search(rf"^## {number}\. .*?(?=^## \d+\.|\Z)", doc, re.M | re.S).group(0)


def main():
    old = PREVIOUS.read_text(encoding="utf-8")
    doc = CURRENT.read_text(encoding="utf-8")
    checks = []
    for number in [1, 3, 4, 5]:
        assert section(old, number) == section(doc, number), number
    checks.append("Antecedent, target, complete feature section and complete model section identical to PROPOSAL-01")
    old_splits = section(old, 6).split("Linaje base:")[0]
    new_splits = section(doc, 6).split("Linaje V4A:")[0]
    assert old_splits == new_splits
    checks.append("All five WF definitions, purge and operating minima unchanged")
    for gate in range(1, 8):
        pattern = rf"^\| G{gate} \|.*$"
        assert re.search(pattern, old, re.M).group(0) == re.search(pattern, doc, re.M).group(0)
    checks.append("G1-G7 unchanged word for word")
    assert section(old, 7).split("Descriptivas sin poder")[0] == section(doc, 7).split("Consistencia high-expansion G8:")[0]
    checks.append("Quality q90 ECDF, ties, bins and original primary metrics unchanged")
    primary_old = re.search(r"^\*\*Población primaria:.*$", old, re.M).group(0)
    assert primary_old == re.search(r"^\*\*Población primaria:.*$", doc, re.M).group(0)
    assert old.split("Elegibilidad causal,")[1].split("**Subgrupo")[0] == doc.split("Elegibilidad causal,")[1].split("**Subgrupo")[0]
    checks.append("Primary population and eligibility unchanged")
    features = []
    for index, name, formula in re.findall(r"^\| (\d+) \| ([^|]+) \| ([^|]+) \|$", section(doc, 4), re.M):
        features.append({"index": int(index), "name": name.strip(), "formula": formula.strip()})
    assert [f["index"] for f in features] == list(range(1, 22))
    assert "V7A-PROPOSAL-02" in doc and "EJECUCIÓN NO AUTORIZADA" in doc

    source_paths = {
        "v6a_events": ROOT / "v6A/results_v6a_diagnostics/diag_v6a_20260913_061332_a7d65462/breakout_events_v6a.csv",
        "v6a_summary": ROOT / "v6A/results_v6a_diagnostics/diag_v6a_20260913_061332_a7d65462/summary_v6a.json",
        "v6a_metadata": ROOT / "v6A/results_v6a_diagnostics/diag_v6a_20260913_061332_a7d65462/execution_metadata_v6a.json",
        "m1_development": ROOT / "v6A/EURUSD_M1_2016_2023.csv",
        "v4a_archived_oos": ROOT / "v4A/results_v4a_diagnostics/diag_v4a_20260903_211402_bcd06e61/oos_predictions_v4a.csv",
        "v4a_archived_metadata": ROOT / "v4A/results_v4a_diagnostics/diag_v4a_20260903_211402_bcd06e61/execution_metadata_v4a.json",
    }
    sources = {key: {"path": str(path), "sha256": sha(path)} for key, path in source_paths.items()}
    assert sources["v6a_events"]["sha256"] == "7900d988c2db6b467a12095f0dd61bb8363781bcb6ba0aaac2eebe86f024fb99"
    assert sources["m1_development"]["sha256"] == "2515ece01a921a13607754879c30d159f3b03c0d85807ba4ef45f08172f0a8c6"
    assert sources["v4a_archived_oos"]["sha256"] == "591456a4ade1c9e1a6160e99c030e6d2f85715913f92a3b4eac92a7198290a39"
    checks.append("Frozen input SHA256 values match already recorded V6A/V4A lineage; no CSV data analysis performed")

    gates = {
        "G1": {"min_oos_rows": 20000, "min_quality_q90_rows": 1000, "min_quality_q90_rows_each_year": 100},
        "G2": {"min_pooled_spearman": 0.10},
        "G3": {"min_pooled_quality_q90_mean_target_atr": 0.20},
        "G4": {"min_pooled_quality_q90_dominance": 0.55},
        "G5": {"min_pooled_quality_q90_uplift_atr": 0.20},
        "G6": {"year_spearman_strictly_greater_than": 0.0, "min_positive_years": 4, "total_years": 5},
        "G7": {"year_quality_q90_mean_target_strictly_greater_than": 0.0, "year_uplift_strictly_greater_than": 0.0, "conditions_simultaneous": True, "min_positive_years": 4, "total_years": 5},
        "G8": {"scope": "V4A high-expansion eligible OOS", "quality_selection": "same V7A q90 percentile relative to full TRAIN, intersect high-expansion", "baseline": "all eligible high-expansion OOS events in the same year, including selected", "year_quality_q90_mean_target_strictly_greater_than": 0.0, "year_uplift_strictly_greater_than": 0.0, "conditions_simultaneous": True, "min_positive_years": 4, "total_years": 5, "empty_or_nonfinite_year": "does not count positive; denominator remains five", "additional_magnitude_threshold": None, "dominance_threshold": None, "sample_size_threshold": None},
    }
    params = {
        "objective": "reg:squarederror", "eval_metric": "rmse", "n_estimators": 200,
        "learning_rate": 0.01, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 1.0,
        "min_child_weight": 1.0, "gamma": 0, "reg_alpha": 0, "reg_lambda": 1,
        "max_delta_step": 0, "max_bin": 256, "base_score": 0.0, "tree_method": "hist",
        "device": "cpu", "random_state": 42, "n_jobs": 1,
    }
    config = {
        "revision": "V7A-PROPOSAL-02", "stage": "BREAKOUT_QUALITY_CONTINUATION_DIAGNOSTICS",
        "conceptual_approval": True, "execution_authorized": False,
        "protocol_path": str(CURRENT), "protocol_sha256": sha(CURRENT),
        "allowed_workspace": str(ROOT), "development_only": True,
        "validation_execution_authorized": False, "test_execution_authorized": False,
        "input_sources": sources,
        "primary_population": "all eligible V6A CONFIRMED events, LONG and SHORT pooled; not restricted to high-expansion",
        "eligibility": {"status": "CONFIRMED", "entry_equals_breakout_plus_minutes": 1, "entry_price_match_atol": 1e-10, "horizon_end_exclusive_limit": "2024-01-01T00:00:00Z", "integrity_failure_action": "abort"},
        "target": {"name": "target_post_breakout_edge_atr", "source": "post_edge_atr", "identity": "post_mfe_atr - post_mae_atr", "identity_atol": 1e-10, "identity_rtol": 1e-10, "horizon_end": "signal timestamp + 1 hour + 600 minutes", "preserve_v6a_partial_horizons": True, "transform": None},
        "features": features,
        "feature_rules": {"historical_information_cutoff": "breakout M1 inclusive", "entry_bar_allowed_fields": ["Open"], "timestamps": "datetime64[ns, UTC]", "lookbacks_exact_clock_minutes": [5, 15, 30], "acceleration_recent_minutes": 5, "acceleration_preceding_minutes": 25, "missing_history_feature_value": "NaN", "complete_history_zero_denominator_value": 0, "volume_log_offset": 1, "future_features_prohibited": True, "raw_direction_or_fold_as_feature": False},
        "model": {"class": "XGBRegressor", "parameters": params, "missing": "NaN (native missing; deserialize to floating NaN)", "sample_weight": None, "fits": 5, "early_stopping": False, "oos_eval_set_during_fit": False, "parameter_search": False, "final_development_refit": False},
        "environment_proposed": {"python": "3.11.9", "xgboost": "3.2.0", "pandas": "3.0.5", "numpy": "2.4.6", "scipy": "1.17.1", "scikit-learn": "1.9.0"},
        "walk_forward": {"assignment": "entry_time_utc", "expanding": True, "shuffle": False, "train_start": "first eligible archived event in 2017", "train_rule": "entry < S and horizon_end <= S", "oos_rule": "S <= entry < E and horizon_end <= E and horizon_end < 2024-01-01T00:00:00Z", "min_train_each_fold": 3000, "min_oos_each_fold": 2000, "folds": [{"v7a_fold": i, "oos_year": y, "S": f"{y}-01-01T00:00:00Z", "E": f"{y+1}-01-01T00:00:00Z"} for i,y in enumerate(range(2019,2024))]},
        "quality_selection": {"source_distribution": "in-sample scores of complete TRAIN from same V7A fold model", "formula": "searchsorted(sorted(train_scores), score, side='right') / len(train_scores)", "comparison": ">=", "percentile": 0.90, "recompute_on_oos": False, "recompute_within_high_expansion": False, "alternate_thresholds": False},
        "v4a_lineage": {"allowed": "consume and verify only per-event archived OOS predictions and percentiles", "retrain": False, "refit": False, "recalibrate": False, "regenerate_models": False, "regenerate_predictions": False, "recompute_percentiles": False, "run_inference_from_v4a_model": False, "per_event_metadata": ["v4a_source_run_id", "v4a_source_fold", "v4a_oos_source_sha256", "v7a_fold"], "source_fold_column": "window in archived V4A OOS, preserved as window in V6A", "alignment_keys": ["signal_timestamp_utc", "target", "source_fold"], "up_down_same_source_fold_required": True, "cannot_prove_lineage_action": "abort without regenerating"},
        "high_expansion": {"definition": "max(train_percentile_up, train_percentile_down) >= 0.90", "percentile_threshold": 0.90, "role": "additional required consistency gate G8; does not change primary TRAIN or evaluation population"},
        "gates": gates, "all_gates_required": True,
        "macro_descriptive": {"scope": "primary population", "years": [2019,2020,2021,2022,2023], "year_weight": 0.2, "macro_mean_edge_q90_atr": "sum(year mean target quality q90) / 5", "macro_uplift_q90_atr": "sum(year mean target quality q90 - year mean target all eligible OOS) / 5", "any_year_undefined": "corresponding macro undefined; no skipna or reweighting", "replaces_pooled": False, "approval_gate": False},
        "authoritative_protocol_sections": {str(i): section(doc, i) for i in range(1,10)},
    }
    write_json(BASE / "config_v7a.json", config)
    write_json(BASE / "feature_schema_v7a.json", {"revision": config["revision"], "count": 21, "features": features, "unchanged_from": "V7A-PROPOSAL-01"})
    diff = "".join(difflib.unified_diff(old.splitlines(True), doc.splitlines(True), fromfile="V7A-PROPOSAL-01/FROZEN_PROTOCOL_V7A.md", tofile="V7A-PROPOSAL-02/FROZEN_PROTOCOL_V7A.md"))
    (BASE / "audit/proposal_01_to_02.diff").write_text(diff, encoding="utf-8")
    checks.append("Configuration and 21-feature schema generated directly from current protocol; no V7A runner invoked or created")
    record = {"record_type": "PROTOCOL_REVISION_NOT_DIAGNOSTIC", "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "revision": config["revision"], "parent_protocol_sha256": sha(PREVIOUS), "protocol_sha256": sha(CURRENT), "config_sha256": sha(BASE / "config_v7a.json"), "feature_schema_sha256": sha(BASE / "feature_schema_v7a.json"), "status": "PENDING_EXPLICIT_EXECUTION_AUTHORIZATION", "config_proposal01_existed": False, "changes": ["G8 high-expansion yearly consistency only", "archived-only V4A provenance and source fold metadata", "descriptive simple five-year macro means"], "checks": checks, "v7a_datasets_built": 0, "v7a_model_fits": 0, "v7a_diagnostic_executions": 0, "v4a_model_executions": 0, "validation_executions": 0, "test_executions": 0}
    write_json(BASE / "audit/proposal_02_verification.json", record)
    snapshot = BASE / "revisions/V7A-PROPOSAL-02"
    snapshot.mkdir(exist_ok=False)
    for name in ["FROZEN_PROTOCOL_V7A.md", "config_v7a.json", "feature_schema_v7a.json"]:
        (snapshot / name).write_bytes((BASE / name).read_bytes())
    artifact_hashes = {str(p.relative_to(BASE)): sha(p) for p in sorted(BASE.rglob("*")) if p.is_file() and p.name != "manifest_sha256.json"}
    write_json(BASE / "manifest_sha256.json", {"revision": config["revision"], "algorithm": "SHA256", "artifacts": artifact_hashes, "frozen_inputs": sources, "manifest_self_hash_excluded": True})
    for name in ["config_v7a.json", "feature_schema_v7a.json", "manifest_sha256.json", "audit/proposal_02_verification.json"]:
        json.loads((BASE / name).read_text(encoding="utf-8"))
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print("Artifact hashes:", len(artifact_hashes))


if __name__ == "__main__":
    main()
