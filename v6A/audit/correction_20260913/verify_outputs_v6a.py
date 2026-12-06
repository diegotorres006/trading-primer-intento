"""Read every official artifact; independently reconcile metrics and frozen gates."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
RUN = BASE / "results_v6a_diagnostics" / "diag_v6a_20260913_061332_a7d65462"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().upper()


def aggregate(frame):
    confirmed = frame.loc[frame.breakout_status.eq("CONFIRMED")]
    resolved = confirmed.loc[confirmed.first_1atr_outcome.isin(["FAVORABLE", "ADVERSE"])]
    result = {
        "signal_rows": len(frame), "confirmed_rows": len(confirmed),
        "confirmation_rate": len(confirmed) / len(frame),
        "ambiguous_same_m1_rows": int(frame.breakout_status.eq("AMBIGUOUS_SAME_M1").sum()),
        "mean_breakout_delay_minutes": confirmed.breakout_delay_minutes.mean(),
        "dominance_rate": confirmed.post_mfe_atr.gt(confirmed.post_mae_atr).mean(),
        "mean_final_return_atr": confirmed.final_return_atr.mean(),
        "first_1atr_resolved_rows": len(resolved),
        "first_1atr_success_rate": resolved.first_1atr_outcome.eq("FAVORABLE").mean(),
    }
    for name in ["post_mfe_atr", "post_mae_atr", "post_edge_atr"]:
        result["mean_" + name] = confirmed[name].mean()
        result["median_" + name] = confirmed[name].median()
    return result


def compare(actual, expected):
    for key, value in actual.items():
        assert np.isclose(value, expected[key], rtol=1e-11, atol=1e-12), (key, value, expected[key])


def main():
    events = pd.read_csv(RUN / "breakout_events_v6a.csv")
    scopes = pd.read_csv(RUN / "expansion_selection_diagnostics_v6a.csv").set_index("scope")
    wf = pd.read_csv(RUN / "walk_forward_diagnostics_v6a.csv").set_index("window")
    summary = read_json(RUN / "summary_v6a.json")
    metadata = read_json(RUN / "execution_metadata_v6a.json")
    log = (RUN / "analysis_system_v6a.log").read_text(encoding="utf-8")
    frozen = read_json(BASE / "frozen_protocol_v6a.json")
    preflight = read_json(AUDIT / "preflight.json")
    assert summary["run_id"] == metadata["run_id"]
    for df in [events, scopes, wf]:
        assert set(df.run_id) == {summary["run_id"]}
    assert len(events) == metadata["oos_rows"] == 39334
    assert not events.duplicated(["window", "timestamp_utc"]).any()
    assert sorted(events.window.unique()) == list(range(7))
    assert (events.high_expansion == events[["train_percentile_up", "train_percentile_down"]].max(axis=1).ge(0.90)).all()
    selected = events.loc[events.high_expansion]
    all_stats = aggregate(events)
    selected_stats = aggregate(selected)
    compare(all_stats, summary["metrics"]["all_oos"])
    compare(selected_stats, summary["metrics"]["high_expansion"])
    for scope, frame in [("ALL_OOS", events), ("HIGH_EXPANSION_Q90", selected), ("NON_SELECTED", events.loc[~events.high_expansion])]:
        compare(aggregate(frame), scopes.loc[scope].to_dict())
    positives = 0
    window_records = []
    for w in range(7):
        frame = selected.loc[selected.window.eq(w)]
        stats = aggregate(frame)
        compare(stats, wf.loc[w].to_dict())
        positive = bool(stats["mean_post_edge_atr"] > 0)
        assert positive == bool(wf.loc[w, "positive_mean_edge_window"])
        positives += positive
        window_records.append({"window": w, "selected": len(frame), "confirmed": stats["confirmed_rows"], "edge_atr": stats["mean_post_edge_atr"], "dominance": stats["dominance_rate"]})

    confirmed = events.loc[events.breakout_status.eq("CONFIRMED")]
    assert np.allclose(confirmed.post_edge_atr, confirmed.post_mfe_atr - confirmed.post_mae_atr)
    assert (confirmed.dominance_correct == confirmed.post_edge_atr.gt(0).astype(float)).all()
    ts = pd.to_datetime(events.timestamp_utc, utc=True)
    close_ts = pd.to_datetime(confirmed.timestamp_utc, utc=True) + pd.Timedelta(hours=1)
    breakout = pd.to_datetime(confirmed.breakout_time_utc, utc=True)
    entry = pd.to_datetime(confirmed.entry_time_utc, utc=True)
    assert (breakout >= close_ts).all() and (breakout < close_ts + pd.Timedelta(minutes=120)).all()
    assert (entry > breakout).all() and (entry < close_ts + pd.Timedelta(minutes=600)).all()
    assert (ts >= pd.Timestamp("2016-01-01", tz="UTC")).all()
    assert (ts + pd.Timedelta(minutes=660) < pd.Timestamp("2024-01-01", tz="UTC")).all()
    assert np.allclose((breakout - close_ts).dt.total_seconds() / 60, confirmed.breakout_delay_minutes)
    assert np.allclose((entry - breakout).dt.total_seconds() / 60, confirmed.entry_delay_after_breakout_minutes)
    assert np.isfinite(confirmed[["entry_price", "post_mfe_atr", "post_mae_atr", "post_edge_atr", "final_return_atr"]]).all().all()
    lift = selected_stats["mean_post_mfe_atr"] / all_stats["mean_post_mfe_atr"]
    assert np.isclose(lift, summary["metrics"]["mfe_lift_high_expansion_vs_all"])
    assert positives == summary["metrics"]["positive_mean_edge_windows"]
    thresholds = frozen["hard_filters"]
    assert summary["hard_filters"] == thresholds == preflight["hard_filters"]
    observed = {
        "min_selected_confirmed_rows": int(selected_stats["confirmed_rows"]),
        "min_selected_mean_edge_atr": float(selected_stats["mean_post_edge_atr"]),
        "min_selected_dominance_rate": float(selected_stats["dominance_rate"]),
        "min_positive_edge_windows": positives,
        "min_selected_mfe_lift_vs_all": float(lift),
    }
    gates = {key: {"observed": value, "minimum": thresholds[key], "pass": bool(value >= thresholds[key])} for key, value in observed.items()}
    rejected = [key.upper() for key in gates if not gates[key]["pass"]]
    assert rejected == summary["rejection_reasons"]
    assert summary["eligible_for_v6b"] == (len(rejected) == 0)
    assert metadata["model_fits_executed"] == metadata["validation_executions"] == metadata["test_executions"] == 0
    assert summary["validation_2024_executed"] is False and summary["test_2025_2026_executed"] is False
    for marker in [summary["run_id"], "Timestamp unit audit OK", "eligible_for_v6b=False", "VALIDATION 2024 NO EJECUTADA", "TEST 2025-2026 NO EJECUTADO", "RUN V6A DIAGNOSTICS END"] + rejected:
        assert marker in log, marker
    assert "Traceback" not in log and "| ERROR |" not in log
    before = read_json(AUDIT / "hashes_before.json")
    for item in before:
        path = Path(item["Path"])
        expected_hash = preflight["corrected_runner_sha256"] if path.name == "run_diagnostics_v6a.py" else item["Hash"]
        assert sha(path) == expected_hash, path

    original = BASE / "results_v6a_diagnostics" / "diag_v6a_20260912_180503_7c6fb3c0"
    old_events = pd.read_csv(original / "breakout_events_v6a.csv", usecols=["breakout_status"])
    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS", "run_id": summary["run_id"], "results_directory": str(RUN),
        "verification": ["All six output artifacts read", "All scope and WF aggregates reconciled", "Five gates recomputed against unchanged preregistered values", "Entry/confirmation chronology and DEVELOPMENT horizons checked", "Input/config/protocol/engine hashes unchanged; runner equals preflight hash"],
        "gates": gates, "eligible_for_v6b": summary["eligible_for_v6b"],
        "status_counts_all": {str(k): int(v) for k,v in events.breakout_status.value_counts().items()},
        "status_counts_selected": {str(k): int(v) for k,v in selected.breakout_status.value_counts().items()},
        "original_run_status_counts": {str(k): int(v) for k,v in old_events.breakout_status.value_counts().items()},
        "windows": window_records,
        "validation_executions": 0, "test_executions": 0,
        "decision": "V6A fails frozen gates; no V6B, no threshold changes, no VALIDATION/TEST execution.",
        "output_sha256": {p.name: sha(p) for p in sorted(RUN.iterdir()) if p.is_file()},
    }
    (AUDIT / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
