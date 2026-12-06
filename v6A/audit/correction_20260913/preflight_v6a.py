"""Pre-run checks: units, causal engine cases, frozen protocol and input lineage.

Run from C:\\cTraderLogs\\v6A with python -B audit/correction_20260913/preflight_v6a.py.
Only DEVELOPMENT inputs are evaluated. No fitting or threshold search.
"""
import hashlib
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import config_v6a as cfg
from breakout_engine_v6a import M1Store, evaluate_signal
from run_diagnostics_v6a import load_and_validate_inputs, load_m1


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().upper()


def main():
    logger = logging.getLogger("preflight")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(AUDIT / "preflight.log", encoding="utf-8")
    logger.addHandler(handler)
    checks = []
    frozen = json.loads((BASE / "frozen_protocol_v6a.json").read_text())
    expected = {
        "min_selected_confirmed_rows": cfg.MIN_SELECTED_CONFIRMED_ROWS,
        "min_selected_mean_edge_atr": cfg.MIN_SELECTED_MEAN_EDGE_ATR,
        "min_selected_dominance_rate": cfg.MIN_SELECTED_DOMINANCE_RATE,
        "min_positive_edge_windows": cfg.MIN_POSITIVE_EDGE_WINDOWS,
        "min_selected_mfe_lift_vs_all": cfg.MIN_SELECTED_MFE_LIFT_VS_ALL,
    }
    assert frozen["hard_filters"] == expected
    assert cfg.EXPANSION_TRAIN_PERCENTILE_THRESHOLD == 0.90
    assert cfg.CONFIRMATION_MINUTES == frozen["breakout_confirmation"]["confirmation_minutes"] == 120
    assert cfg.HORIZON_MINUTES == frozen["diagnostic_horizon"]["minutes_from_signal_close"] == 600
    assert cfg.FIRST_PASSAGE_ATR == frozen["diagnostic_horizon"]["first_passage_distance_atr"] == 1
    assert cfg.ENTRY_DELAY_TO_NEXT_M1 is True
    before = json.loads((AUDIT / "hashes_before.json").read_text(encoding="utf-8-sig"))
    for item in before:
        path = Path(item["Path"])
        if path.name != "run_diagnostics_v6a.py":
            assert sha(path) == item["Hash"], str(path)
    checks.append("Frozen protocol, config, engine, data and predictions hashes unchanged")

    # Actual inference in this runtime reproduces the original factor-1000 issue.
    raw = pd.to_datetime(pd.Series(["2016-01-04 01:00:00"]), utc=True)
    normalized = raw.astype("datetime64[ns, UTC]")
    assert int(normalized.astype("int64").iloc[0]) == raw.iloc[0].value
    unit_evidence = {
        "inferred_dtype": str(raw.dtype),
        "raw_integer": int(raw.astype("int64").iloc[0]),
        "timestamp_value_ns": int(raw.iloc[0].value),
        "corrected_dtype": str(normalized.dtype),
    }
    checks.append("Explicit nanoseconds agree with Timestamp.value")

    signal = pd.Timestamp("2016-01-04 00:00:00", tz="UTC")
    times = pd.date_range("2016-01-04 01:00:00", periods=3, freq="min", tz="UTC").as_unit("ns").asi8

    def evaluate(high, low, open_, ts=times):
        m1 = M1Store(ts, np.array(open_, float), np.array(high, float), np.array(low, float), np.array(open_, float))
        return evaluate_signal(signal, 101, 99, 1, m1, 120, 600, 1)

    long = evaluate([110, 101, 102], [100, 100, 100], [100, 100, 101])
    assert long["breakout_status"] == "CONFIRMED" and long["breakout_direction"] == "LONG"
    assert long["entry_time_utc"] == pd.Timestamp("2016-01-04 01:01:00", tz="UTC")
    assert long["breakout_delay_minutes"] == 0 and long["entry_delay_after_breakout_minutes"] == 1
    assert long["post_mfe_atr"] == 2 and long["post_mae_atr"] == 0  # confirmation high 110 excluded
    short = evaluate([100, 100, 100], [90, 99, 98], [100, 100, 99])
    assert short["breakout_status"] == "CONFIRMED" and short["breakout_direction"] == "SHORT"
    assert short["post_mfe_atr"] == 2 and short["post_mae_atr"] == 0
    assert evaluate([101, 100, 100], [99, 100, 100], [100]*3)["breakout_status"] == "AMBIGUOUS_SAME_M1"
    assert evaluate([100]*3, [100]*3, [100]*3)["breakout_status"] == "NO_BREAKOUT"
    later = times + 120 * 60 * 1_000_000_000
    assert evaluate([102]*3, [100]*3, [100]*3, later)["breakout_status"] == "NO_M1_CONFIRMATION_DATA"
    checks.append("Five synthetic causal cases: LONG, SHORT, same-M1 ambiguity, no breakout, confirmation endpoint excluded")

    base = load_and_validate_inputs(BASE / "dataset_v4a.csv", BASE / "oos_predictions_v4a.csv", logger)
    m1 = load_m1(BASE / "EURUSD_M1_2016_2023.csv", logger)
    assert len(base) == 39334 and int(base["high_expansion"].sum()) == 6060
    assert str(base["timestamp_utc"].dtype) == "datetime64[ns, UTC]"
    assert base["timestamp_utc"].min() >= pd.Timestamp("2016-01-01", tz="UTC")
    # This also prevents the outcome horizon from reaching VALIDATION.
    assert base["timestamp_utc"].max() + pd.Timedelta(minutes=660) <= pd.Timestamp("2024-01-01", tz="UTC")
    assert np.isfinite(base[["high", "low", "atr_14", "train_percentile_up", "train_percentile_down"]].to_numpy()).all()
    assert (base["atr_14"] > 0).all() and (base["high"] >= base["low"]).all()
    assert all(np.isfinite(a).all() for a in [m1.open_, m1.high, m1.low, m1.close])
    assert (m1.high >= np.maximum(m1.open_, m1.close)).all()
    assert (m1.low <= np.minimum(m1.open_, m1.close)).all()
    c0 = np.searchsorted(m1.ts_ns, base["timestamp_utc"].iloc[0].value + 3600 * 1_000_000_000)
    c1 = np.searchsorted(m1.ts_ns, base["timestamp_utc"].iloc[0].value + 10800 * 1_000_000_000)
    assert c1 > c0
    checks.append("Actual DEVELOPMENT inputs align in ns; all OOS outcome horizons before 2024; finite valid OHLC/ATR")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "checks": checks, "unit_evidence": unit_evidence,
        "oos_rows": len(base), "selected_rows": int(base["high_expansion"].sum()),
        "oos_first": str(base["timestamp_utc"].min()), "oos_last": str(base["timestamp_utc"].max()),
        "m1_rows": len(m1.ts_ns),
        "m1_first": str(pd.Timestamp(int(m1.ts_ns[0]), unit="ns", tz="UTC")),
        "m1_last": str(pd.Timestamp(int(m1.ts_ns[-1]), unit="ns", tz="UTC")),
        "hard_filters": expected, "corrected_runner_sha256": sha(BASE / "run_diagnostics_v6a.py"),
        "validation_executions": 0, "test_executions": 0,
    }
    (AUDIT / "preflight.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
