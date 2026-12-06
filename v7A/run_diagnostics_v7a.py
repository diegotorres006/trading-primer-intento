"""Single authorized V7A-PROPOSAL-02 run; audit failure terminates without retry."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json
import logging
import platform
import shutil
import sys
import traceback

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OFFICIAL_SHA = "978c5a4115f13437ae9d20f2cb80fc6e46adb000566358d49c21981e0f3d584f"
DEV_START = pd.Timestamp("2016-01-01", tz="UTC")
DEV_END = pd.Timestamp("2024-01-01", tz="UTC")
MINUTE_NS = 60_000_000_000
CONTEXT_FIELDS = ["timestamp_utc", "breakout_time_utc", "breakout_direction", "signal_high", "signal_low", "atr_14", "predicted_up_atr", "predicted_down_atr", "train_percentile_up", "train_percentile_down"]


class InvalidRun(Exception):
    pass


class InsufficientData(Exception):
    pass


def require(condition, message):
    if not bool(condition):
        raise InvalidRun(message)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, value):
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc_series(series):
    return pd.to_datetime(series, utc=True, errors="raise").astype("datetime64[ns, UTC]")


def save_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.17g")


def setup_log(run):
    logger = logging.getLogger("v7a")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in [logging.FileHandler(run / "analysis_system_v7a.log", encoding="utf-8"), logging.StreamHandler()]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def freeze_and_check(config, run, auth):
    require(sha(BASE / "FROZEN_PROTOCOL_V7A.md") == OFFICIAL_SHA == auth["official_protocol_sha256"] == config["protocol_sha256"], "Official protocol hash mismatch")
    require(auth["execution_authorized"] and auth["development_only"], "Explicit authorized DEVELOPMENT execution missing")
    require(not auth["validation_execution_authorized"] and not auth["test_execution_authorized"] and not auth["v7b_authorized"], "Forbidden phase authorization state")
    manifest = read_json(BASE / "manifest_sha256.json")
    checked = {}
    for rel, expected in manifest["artifacts"].items():
        path = BASE / rel
        actual = sha(path)
        require(actual == expected, f"Frozen artifact changed: {path}")
        checked[str(path)] = actual
    for source in config["input_sources"].values():
        require(sha(source["path"]) == source["sha256"], f"Frozen input changed: {source['path']}")
        checked[source["path"]] = source["sha256"]
    versions = {"python": platform.python_version()}
    versions.update({p: importlib.metadata.version(p) for p in ["xgboost", "pandas", "numpy", "scipy", "scikit-learn"]})
    require(versions == config["environment_proposed"], "Runtime differs from proposed frozen environment")
    snapshot = run / "source_snapshot"
    snapshot.mkdir(exist_ok=False)
    for path in [BASE / "FROZEN_PROTOCOL_V7A.md", BASE / "config_v7a.json", BASE / "feature_schema_v7a.json", BASE / "manifest_sha256.json", *sorted(BASE.glob("*.py"))]:
        shutil.copy2(path, snapshot / path.name)
        checked[str(path)] = sha(path)
    save_json(run / "source_hashes_before.json", checked)
    save_json(run / "effective_execution_configuration.json", {"frozen_configuration": config, "separate_user_authorization": auth, "runtime": versions, "command": "python -B run_diagnostics_v7a.py", "note": "Frozen configuration remains unchanged; explicit later user authorization governs this run."})
    return checked, versions


def load_m1(config):
    frame = pd.read_csv(config["input_sources"]["m1_development"]["path"], usecols=["TimestampUTC", "Open", "High", "Low", "Close", "TickVolume"], float_precision="round_trip")
    frame["TimestampUTC"] = utc_series(frame.TimestampUTC)
    require(frame.TimestampUTC.notna().all(), "M1 NaT")
    require(frame.TimestampUTC.is_monotonic_increasing and not frame.TimestampUTC.duplicated().any(), "M1 timestamps must be ordered and unique")
    require(((frame.TimestampUTC >= DEV_START) & (frame.TimestampUTC < DEV_END)).all(), "M1 outside DEVELOPMENT")
    ts = frame.TimestampUTC.astype("int64").to_numpy()
    require(np.all(ts % MINUTE_NS == 0), "M1 timestamps not aligned to exact minute")
    require(int(ts[0]) == frame.TimestampUTC.iloc[0].value, "Timestamp resolution mismatch")
    for col in ["Open", "High", "Low", "Close", "TickVolume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    require(np.isfinite(frame[["Open", "High", "Low", "Close"]]).all().all(), "Invalid historical M1 OHLC")
    require((frame.High >= frame[["Open", "Close", "Low"]].max(axis=1)).all(), "M1 high integrity failure")
    require((frame.Low <= frame[["Open", "Close", "High"]].min(axis=1)).all(), "M1 low integrity failure")
    volume_invalid = ~np.isfinite(frame.TickVolume) | frame.TickVolume.lt(0)
    frame.loc[volume_invalid, "TickVolume"] = np.nan
    frame = frame.set_index("TimestampUTC")
    return frame, {"rows": len(frame), "first": frame.index.min(), "last": frame.index.max(), "timestamp_dtype": str(frame.index.dtype), "invalid_tickvolume_rows_encoded_nan": int(volume_invalid.sum()), "history_policy": "No OHLC fill, no timestamp sorting/deduplication/repair; invalid OHLC aborts"}


def audit_events(config, m1, run, logger):
    events = pd.read_csv(config["input_sources"]["v6a_events"]["path"], float_precision="round_trip")
    require(len(events) == 39334, "Unexpected source V6A rows")
    for col in ["timestamp_utc", "breakout_time_utc", "entry_time_utc"]:
        events[col] = utc_series(events[col])
    require(events.timestamp_utc.notna().all() and not events.duplicated(["window", "timestamp_utc"]).any(), "Invalid or duplicate V6A signal key")
    events["horizon_end_utc"] = events.timestamp_utc + pd.Timedelta(minutes=660)
    require(((events.timestamp_utc >= DEV_START) & (events.horizon_end_utc < DEV_END)).all(), "Source signal/horizon outside DEVELOPMENT")
    require((events.high_expansion == events[["train_percentile_up", "train_percentile_down"]].max(axis=1).ge(0.90)).all(), "Frozen V4A high-expansion flag mismatch")
    confirmed = events.loc[events.breakout_status.eq("CONFIRMED")].copy()
    require(len(confirmed) == 36432, "Unexpected CONFIRMED source count")
    require(confirmed.breakout_direction.isin(["LONG", "SHORT"]).all(), "Invalid frozen direction")
    needed = ["signal_high", "signal_low", "atr_14", "entry_price", "post_mfe_atr", "post_mae_atr", "post_edge_atr", "predicted_up_atr", "predicted_down_atr", "train_percentile_up", "train_percentile_down"]
    require(np.isfinite(confirmed[needed]).all().all() and confirmed.atr_14.gt(0).all(), "Invalid essential event numeric fields")
    require(confirmed.signal_high.ge(confirmed.signal_low).all(), "Invalid signal H1 levels")
    require(np.allclose(confirmed.post_edge_atr, confirmed.post_mfe_atr - confirmed.post_mae_atr, atol=1e-10, rtol=1e-10), "Frozen target MFE-MAE identity failed")
    close_signal = confirmed.timestamp_utc + pd.Timedelta(hours=1)
    require((confirmed.breakout_time_utc >= close_signal).all() and (confirmed.breakout_time_utc < close_signal + pd.Timedelta(minutes=120)).all(), "Breakout outside frozen confirmation interval")
    require((confirmed.entry_time_utc > confirmed.breakout_time_utc).all() and (confirmed.entry_time_utc < confirmed.horizon_end_utc).all(), "Entry chronology invalid")
    bidx = m1.index.get_indexer(confirmed.breakout_time_utc)
    eidx = m1.index.get_indexer(confirmed.entry_time_utc)
    require((bidx >= 0).all() and (eidx >= 0).all() and np.array_equal(eidx, bidx+1), "Entry not next available M1 after confirmation")
    require(np.allclose(m1.Open.to_numpy()[eidx], confirmed.entry_price, atol=1e-10, rtol=0), "Frozen entry Open mismatch")
    aggregate = m1.groupby(m1.index.floor("h")).agg({"High": "max", "Low": "min"})
    aligned = aggregate.reindex(confirmed.timestamp_utc)
    require(np.allclose(aligned.High, confirmed.signal_high, atol=1e-10, rtol=0) and np.allclose(aligned.Low, confirmed.signal_low, atol=1e-10, rtol=0), "H1 breakout level mismatch with M1 history")
    highs, lows, times = m1.High.to_numpy(), m1.Low.to_numpy(), m1.index.asi8
    for j, (row, bi) in enumerate(zip(confirmed.itertuples(index=False), bidx), 1):
        start_idx = int(np.searchsorted(times, (row.timestamp_utc + pd.Timedelta(hours=1)).value))
        u = np.flatnonzero(highs[start_idx:bi+1] >= row.signal_high)
        d = np.flatnonzero(lows[start_idx:bi+1] <= row.signal_low)
        first_u = start_idx + u[0] if len(u) else np.inf
        first_d = start_idx + d[0] if len(d) else np.inf
        require(min(first_u, first_d) == bi and first_u != first_d, "Frozen breakout first-touch/ambiguity mismatch")
        require(row.breakout_direction == ("LONG" if first_u < first_d else "SHORT"), "Frozen breakout direction mismatch")
    exact = confirmed.entry_time_utc.eq(confirmed.breakout_time_utc + pd.Timedelta(minutes=1))
    excluded = confirmed.loc[~exact, ["window", "timestamp_utc", "breakout_time_utc", "entry_time_utc", "horizon_end_utc"]].copy()
    excluded["reason"] = "ENTRY_NOT_EXACTLY_BREAKOUT_PLUS_1_MINUTE"
    save_csv(excluded, run / "causal_exclusions_v7a.csv")
    eligible = confirmed.loc[exact].copy()
    eligible["event_id"] = [hashlib.sha256(f"{r.timestamp_utc.isoformat()}|{r.breakout_time_utc.isoformat()}|{r.entry_time_utc.isoformat()}".encode()).hexdigest()[:24] for r in eligible.itertuples(index=False)]
    require(not eligible.event_id.duplicated().any(), "Event identifier collision")
    eligible["target_post_breakout_edge_atr"] = eligible.post_edge_atr
    logger.info("Event audit PASS | source=%d | confirmed=%d | exact_entry=%d | gap_excluded=%d", len(events), len(confirmed), len(eligible), len(excluded))
    return events, eligible, {"source_events": len(events), "source_confirmed": len(confirmed), "eligible_exact_entry": len(eligible), "excluded_entry_gaps": len(excluded), "entry_price_match_atol": 1e-10, "first_touch_confirmations_checked": len(confirmed), "h1_high_low_alignment_checked": len(confirmed), "maximum_horizon": eligible.horizon_end_utc.max(), "target_identity": "PASS"}


def construct_matrix(eligible, m1, config, run, logger):
    from features_v7a import extract_features
    names = [f["name"] for f in config["features"]]
    rows = []
    eligible = eligible.sort_values(["entry_time_utc", "breakout_time_utc", "timestamp_utc"], kind="stable").reset_index(drop=True)
    for j, row in enumerate(eligible.to_dict("records"), 1):
        context = {key: row[key] for key in CONTEXT_FIELDS}
        features = extract_features(m1, context, float(row["entry_price"]))
        require(list(features) == names, "Feature schema/order mismatch")
        require(not np.isinf(np.asarray(list(features.values()), dtype=float)).any(), "Infinite feature")
        features["event_id"] = row["event_id"]
        rows.append(features)
        if j % 5000 == 0 or j == len(eligible):
            logger.info("Causal features | %d/%d", j, len(eligible))
    X = pd.DataFrame(rows)[["event_id"] + names]
    save_csv(X, run / "features_v7a.csv")
    meta_columns = ["event_id", "timestamp_utc", "breakout_time_utc", "entry_time_utc", "horizon_end_utc", "breakout_direction", "v4a_source_run_id", "v4a_source_fold", "v4a_oos_source_sha256", "high_expansion", "target_post_breakout_edge_atr", "post_mfe_atr", "post_mae_atr", "final_return_atr", "first_1atr_outcome"]
    metadata = eligible[meta_columns].copy()
    metadata["max_historical_source_open_utc"] = metadata.breakout_time_utc
    metadata["max_historical_source_available_utc"] = metadata.breakout_time_utc + pd.Timedelta(minutes=1)
    metadata["entry_open_available_utc"] = metadata.entry_time_utc
    require((metadata.max_historical_source_available_utc <= metadata.entry_time_utc).all(), "Feature availability exceeds decision time")
    save_csv(metadata, run / "event_labels_and_source_audit_v7a.csv")
    # Only now join labels to the independently constructed feature table.
    frame = metadata.merge(X, on="event_id", validate="one_to_one", how="inner")
    require(len(frame) == len(eligible), "Feature/label event alignment loss")
    return frame, {"rows": len(frame), "feature_count": len(names), "feature_names": names, "nan_rows_per_feature": X[names].isna().sum().to_dict(), "features_sha256": sha(run / "features_v7a.csv"), "label_source_audit_sha256": sha(run / "event_labels_and_source_audit_v7a.csv"), "max_feature_availability_lag_seconds": float((metadata.max_historical_source_available_utc - metadata.entry_time_utc).dt.total_seconds().max()), "all_features_available_by_entry": True}


def make_splits(frame, config, run):
    manifests, folds, counts = [], [], []
    for spec in config["walk_forward"]["folds"]:
        S, E = pd.Timestamp(spec["S"]), pd.Timestamp(spec["E"])
        train = frame.entry_time_utc.lt(S) & frame.horizon_end_utc.le(S)
        oos = frame.entry_time_utc.ge(S) & frame.entry_time_utc.lt(E) & frame.horizon_end_utc.le(E) & frame.horizon_end_utc.lt(DEV_END)
        require(not (train & oos).any(), "Split train/OOS overlap")
        require(frame.loc[train, "horizon_end_utc"].le(S).all(), "Unavailable TRAIN label")
        piece = frame[["event_id", "timestamp_utc", "entry_time_utc", "horizon_end_utc", "v4a_source_fold"]].copy()
        piece["v7a_fold"], piece["oos_year"] = spec["v7a_fold"], spec["oos_year"]
        piece["role"] = "OUTSIDE_THIS_FOLD"
        piece.loc[frame.entry_time_utc.lt(S) & ~train, "role"] = "PURGED_TRAIN_LABEL_HORIZON"
        piece.loc[frame.entry_time_utc.ge(S) & frame.entry_time_utc.lt(E) & ~oos, "role"] = "PURGED_OOS_LABEL_HORIZON"
        piece.loc[train, "role"], piece.loc[oos, "role"] = "TRAIN", "OOS"
        manifests.append(piece)
        count = {**spec, "train_rows": int(train.sum()), "oos_rows": int(oos.sum()), "train_max_horizon": frame.loc[train, "horizon_end_utc"].max(), "oos_max_horizon": frame.loc[oos, "horizon_end_utc"].max(), "purged_train_rows": int(piece.role.eq("PURGED_TRAIN_LABEL_HORIZON").sum()), "purged_oos_rows": int(piece.role.eq("PURGED_OOS_LABEL_HORIZON").sum())}
        counts.append(count)
        folds.append((spec, train, oos))
    save_csv(pd.concat(manifests, ignore_index=True), run / "split_manifest_v7a.csv")
    save_json(run / "split_counts_v7a.json", counts)
    oos_ids = pd.concat([frame.loc[oos, "event_id"] for _,_,oos in folds])
    require(not oos_ids.duplicated().any(), "An event belongs to more than one OOS fold")
    if any(c["train_rows"] < 3000 or c["oos_rows"] < 2000 for c in counts):
        raise InsufficientData("Frozen operating sample minima not satisfied in all five years")
    return folds, counts


def main():
    context = read_json(BASE / "audit/current_authorized_run.json")
    run = Path(context["run_dir"])
    require(run.is_relative_to(BASE / "results_v7a_diagnostics"), "Run path outside authorized results root")
    marker = run / "execution_started.json"
    if marker.exists():
        raise RuntimeError("Run already started; automatic retry prohibited")
    save_json(marker, {"started_at_utc": datetime.now(timezone.utc), "run_id": context["run_id"]})
    logger = setup_log(run)
    config = read_json(BASE / "config_v7a.json")
    auth = read_json(run / "authorization_v7a.json")
    audit = {"status": "RUNNING", "run_id": context["run_id"], "audits_completed": []}
    metadata = {**context, "stage": config["stage"], "revision": config["revision"], "development_only": True, "model_fits_started": 0, "model_fits_completed": 0, "v4a_model_executions": 0, "validation_executions": 0, "test_executions": 0, "v7b_executions": 0}
    sources_before = {}
    exit_code = 0
    try:
        logger.info("V7A OFFICIAL RUN START | %s | protocol_sha256=%s", context["run_id"], OFFICIAL_SHA)
        sources_before, versions = freeze_and_check(config, run, auth)
        metadata["runtime"] = versions
        audit["audits_completed"].append("frozen_artifacts_sources_authorization_runtime")
        m1, audit["m1_integrity"] = load_m1(config)
        audit["audits_completed"].append("m1_integrity_and_datetime64_ns")
        events, eligible, audit["event_integrity"] = audit_events(config, m1, run, logger)
        audit["audits_completed"].append("v6a_target_timestamp_entry_first_touch_and_h1_integrity")
        from lineage_v7a import audit_v4a_lineage
        archived = pd.read_csv(config["input_sources"]["v4a_archived_oos"]["path"], float_precision="round_trip")
        audit["v4a_lineage"] = audit_v4a_lineage(eligible, archived, config, run)
        require(audit["v4a_lineage"].get("status") == "PASS", f"V4A lineage audit failed: {audit['v4a_lineage']}")
        for evidence in audit["v4a_lineage"].get("sources", {}).values():
            if "sha256" in evidence:
                sources_before[evidence["path"]] = evidence["sha256"]
        save_json(run / "source_hashes_before.json", sources_before)
        audit["audits_completed"].append("archived_v4a_lineage_and_actual_train_label_availability")
        eligible["v4a_source_run_id"] = read_json(config["input_sources"]["v4a_archived_metadata"]["path"])["run_id"]
        eligible["v4a_source_fold"] = eligible.window.astype(int)
        eligible["v4a_oos_source_sha256"] = config["input_sources"]["v4a_archived_oos"]["sha256"]
        from features_v7a import run_synthetic_audits
        audit["synthetic_causality"] = run_synthetic_audits()
        require(audit["synthetic_causality"].get("status") == "PASSED", "Synthetic future-invariance/reflection audit failed")
        audit["audits_completed"].append("synthetic_future_invariance_reflection_and_clock_missingness")
        logger.info("Synthetic and lineage audits PASS | building causal feature matrix")
        frame, audit["features"] = construct_matrix(eligible, m1, config, run, logger)
        audit["audits_completed"].append("causal_21_feature_matrix_and_separate_label_join")
        folds, audit["splits"] = make_splits(frame, config, run)
        audit["audits_completed"].append("five_new_annual_wf_and_label_interval_purge")
        audit["status"], audit["all_audits_passed_at_utc"] = "PASS", datetime.now(timezone.utc)
        save_json(run / "data_audit_v7a.json", audit)
        logger.info("ALL PRE-FIT AUDITS PASS | fits_started=0 | eligible=%d", len(frame))
        # No model fit is reachable before every audit above passes.
        from xgboost import XGBRegressor
        names = [f["name"] for f in config["features"]]
        model_dir = run / "models"
        model_dir.mkdir()
        oos_parts, importances = [], []
        for spec, train_mask, oos_mask in folds:
            train, oos = frame.loc[train_mask], frame.loc[oos_mask]
            model = XGBRegressor(**config["model"]["parameters"], missing=np.nan)
            metadata["model_fits_started"] += 1
            save_json(run / "execution_metadata_v7a.json", metadata)
            logger.info("FIT START | fold=%d | year=%d | train=%d | oos=%d | fit_number=%d/5", spec["v7a_fold"], spec["oos_year"], len(train), len(oos), metadata["model_fits_started"])
            model.fit(train[names], train.target_post_breakout_edge_atr)
            metadata["model_fits_completed"] += 1
            model.save_model(model_dir / f"v7a_fold_{spec['v7a_fold']}.ubj")
            (model_dir / f"v7a_fold_{spec['v7a_fold']}_booster_config.json").write_text(model.get_booster().save_config(), encoding="utf-8")
            train_scores = model.predict(train[names])
            scores = model.predict(oos[names])
            require(np.isfinite(train_scores).all() and np.isfinite(scores).all(), "Nonfinite model score")
            train_export = train[["event_id", "entry_time_utc", "horizon_end_utc", "target_post_breakout_edge_atr"]].copy()
            train_export["v7a_fold"], train_export["predicted_edge_atr"] = spec["v7a_fold"], train_scores
            save_csv(train_export, run / f"train_predictions_v7a_fold_{spec['v7a_fold']}.csv")
            out = oos.drop(columns=names).copy()
            out["run_id"], out["v7a_fold"], out["oos_year"] = context["run_id"], spec["v7a_fold"], spec["oos_year"]
            out["predicted_edge_atr"] = scores
            out["quality_train_percentile"] = np.searchsorted(np.sort(train_scores), scores, side="right") / len(train_scores)
            out["quality_q90"] = out.quality_train_percentile.ge(0.90)
            out["train_target_mean"] = train.target_post_breakout_edge_atr.mean()
            save_csv(out, run / f"oos_predictions_v7a_fold_{spec['v7a_fold']}.csv")
            oos_parts.append(out)
            gain = model.get_booster().get_score(importance_type="gain")
            total_gain = sum(gain.values())
            for name in names:
                importances.append({"run_id": context["run_id"], "v7a_fold": spec["v7a_fold"], "oos_year": spec["oos_year"], "feature": name, "gain": gain.get(name, 0.0), "normalized_gain": gain.get(name, 0.0)/total_gain if total_gain else 0.0})
            logger.info("FIT END | fold=%d | trees=%d | fits_completed=%d/5", spec["v7a_fold"], model.get_booster().num_boosted_rounds(), metadata["model_fits_completed"])
            require(model.get_booster().num_boosted_rounds() == 200, "Model tree count differs from frozen 200")
        require(metadata["model_fits_started"] == metadata["model_fits_completed"] == 5, "Expected exactly five V7A fits")
        save_csv(pd.concat(oos_parts, ignore_index=True), run / "oos_predictions_v7a.csv")
        save_csv(pd.DataFrame(importances), run / "feature_importance_v7a.csv")
        # Re-open archived OOS and TRAIN score files; ECDF and all gates use files.
        oos_disk = pd.read_csv(run / "oos_predictions_v7a.csv", float_precision="round_trip")
        for spec, _, _ in folds:
            tr = pd.read_csv(run / f"train_predictions_v7a_fold_{spec['v7a_fold']}.csv", float_precision="round_trip")
            mask = oos_disk.v7a_fold.eq(spec["v7a_fold"])
            percentile = np.searchsorted(np.sort(tr.predicted_edge_atr.to_numpy()), oos_disk.loc[mask, "predicted_edge_atr"], side="right") / len(tr)
            require(np.array_equal(percentile, oos_disk.loc[mask, "quality_train_percentile"].to_numpy()), "ECDF mismatch after CSV reread")
            require(np.array_equal(percentile >= 0.90, oos_disk.loc[mask, "quality_q90"].to_numpy()), "Quality q90 flag mismatch after CSV reread")
        from metrics_v7a import export_metrics
        result = export_metrics(oos_disk, config, run)
        summary = read_json(run / "summary_v7a.json")
        summary.update({"run_id": context["run_id"], "official_protocol_sha256": OFFICIAL_SHA, "model_fits_executed": 5, "data_audit_status": "PASS", "validation_executions": 0, "test_executions": 0, "v4a_model_executions": 0, "v7b_executions": 0})
        save_json(run / "summary_v7a.json", summary)
        metadata["status"] = summary["final_status"]
        save_json(run / "oos_file_recalculation_audit_v7a.json", {"status": "PASS", "gates_computed_from": "oos_predictions_v7a.csv", "oos_sha256": sha(run / "oos_predictions_v7a.csv"), "train_ecdf_recomputed_from_each_saved_train_prediction_file": True, "exactly_five_fits": True})
        logger.info("V7A DIAGNOSTIC RESULT | status=%s | fits=5 | OOS=%d", metadata["status"], len(oos_disk))
    except Exception as exc:
        exit_code = 2
        status = "INSUFFICIENT_DATA" if isinstance(exc, InsufficientData) else "INVALID_RUN"
        metadata["status"], metadata["error"] = status, str(exc)
        audit["status"] = status
        audit["error"] = str(exc)
        save_json(run / "data_audit_v7a.json", audit)
        save_json(run / "summary_v7a.json", {"run_id": context["run_id"], "official_protocol_sha256": OFFICIAL_SHA, "final_status": status, "error": str(exc), "model_fits_started": metadata["model_fits_started"], "model_fits_completed": metadata["model_fits_completed"], "gates": {f"G{i}": {"status": "NOT_EVALUATED", "reason": status} for i in range(1,9)}, "validation_executions": 0, "test_executions": 0, "v7b_executions": 0})
        (run / "exception_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        logger.exception("RUN STOPPED | %s | no retry or changes permitted", status)
    finally:
        after = {path: sha(path) for path in sources_before}
        source_unchanged = after == sources_before
        save_json(run / "source_hashes_after.json", {"unchanged": source_unchanged, "sha256": after})
        if not source_unchanged:
            metadata["status"] = "INVALID_RUN"
            metadata["error"] = "Source/config/code changed during run"
            summary = read_json(run / "summary_v7a.json")
            summary["final_status"], summary["integrity_error"] = "INVALID_RUN", metadata["error"]
            save_json(run / "summary_v7a.json", summary)
            exit_code = 2
        metadata["finished_at_utc"] = datetime.now(timezone.utc)
        metadata["source_hashes_unchanged"] = source_unchanged
        save_json(run / "execution_metadata_v7a.json", metadata)
        logger.info("NO VALIDATION 2024 | NO TEST 2025-2026 | NO V7B | RUN END | %s", metadata.get("status"))
        for handler in logger.handlers:
            handler.flush()
        artifacts = {str(p.relative_to(run)): sha(p) for p in sorted(run.rglob("*")) if p.is_file() and p.name != "manifest_sha256.json"}
        save_json(run / "manifest_sha256.json", {"run_id": context["run_id"], "official_protocol_sha256": OFFICIAL_SHA, "algorithm": "SHA256", "artifacts": artifacts})
        print(json.dumps(clean({"run_dir": run, "status": metadata.get("status"), "fits_started": metadata["model_fits_started"], "fits_completed": metadata["model_fits_completed"]}), indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
