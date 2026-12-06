"""Read-only V4A lineage checks for the authorized V7A protocol.

No V4A code is imported or executed. No V4A model is loaded, fitted, used
for inference, recalibrated, or regenerated. Importing this module performs
no audit and creates no artifacts. The runner must call the public function.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


SERIALIZATION_ATOL = 1e-14
SERIALIZATION_RTOL = 0.0
DEVELOPMENT_START = pd.Timestamp("2016-01-01", tz="UTC")
DEVELOPMENT_END = pd.Timestamp("2024-01-01", tz="UTC")
TARGETS = {"up": "UP_EXCURSION", "down": "DOWN_EXCURSION"}


class LineageIntegrityError(RuntimeError):
    pass


def _require(condition, message):
    if not bool(condition):
        raise LineageIntegrityError(message)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ns(values):
    return pd.to_datetime(values, utc=True, errors="raise").astype("datetime64[ns, UTC]")


def _literal_config(path):
    """Read constants through AST without importing/executing V4A."""
    result = {}
    for statement in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(statement, ast.Assign):
            try:
                value = ast.literal_eval(statement.value)
            except (ValueError, TypeError):
                continue
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = value
    return result


def _development_timestamp_prefix(path, expected_rows, run_dir):
    """Consume exactly the archived DEVELOPMENT prefix, parse only its time.

    Binary readline stops at the prescribed row count. No row from 2024+ is
    requested or parsed. Hashes cover the actual consumed DEVELOPMENT byte
    prefix and its timestamp-only projection, not the rest of the mixed file.
    """
    timestamps = []
    prefix_hash = hashlib.sha256()
    with path.open("rb") as stream:
        header = stream.readline()
        prefix_hash.update(header)
        fields = header.decode("utf-8-sig").strip().split(",")
        _require(fields.count("timestamp_utc") == 1, "H1 source timestamp header missing/duplicate")
        position = fields.index("timestamp_utc")
        for i in range(expected_rows):
            line = stream.readline()
            _require(bool(line), f"H1 source ended before DEVELOPMENT row {i}")
            prefix_hash.update(line)
            # Only the prefix ending at timestamp is parsed. All subsequent
            # fields, including realized labels, remain opaque source bytes.
            values = line.split(b",", position + 1)
            _require(len(values) > position, f"H1 row {i} lacks timestamp")
            timestamps.append(values[position].decode("utf-8").strip().strip('"'))
        bytes_consumed = stream.tell()
    series = _ns(pd.Series(timestamps, name="timestamp_utc"))
    _require(len(series) == expected_rows, "H1 DEVELOPMENT prefix row count differs")
    _require(series.notna().all() and series.is_monotonic_increasing,
             "H1 DEVELOPMENT timestamps invalid or unordered")
    _require(not series.duplicated().any(), "H1 DEVELOPMENT timestamps duplicate")
    _require(((series >= DEVELOPMENT_START) & (series < DEVELOPMENT_END)).all(),
             "H1 timestamp prefix contains a non-DEVELOPMENT date")
    _require((series.dt.floor("h") == series).all(), "H1 timestamps not aligned to hour opens")
    projection = run_dir / "v4a_development_timestamp_evidence.csv"
    pd.DataFrame({"development_position": np.arange(len(series)),
                  "timestamp_utc": series}).to_csv(projection, index=False)
    return series, {
        "path": str(path),
        "columns_parsed": ["timestamp_utc"],
        "rows_parsed": expected_rows,
        "bytes_consumed": bytes_consumed,
        "development_prefix_sha256": prefix_hash.hexdigest(),
        "prefix_hash_scope": "header plus first 49404 data records only; no 2024+ records",
        "first_timestamp_utc": series.iloc[0].isoformat(),
        "last_timestamp_utc": series.iloc[-1].isoformat(),
        "projection_path": str(projection),
        "projection_sha256": _sha256(projection),
        "justification": "Historical auxiliary timestamp evidence needed to establish the actual close of the tenth available H1 consumed by the last TRAIN label; no target, feature, OHLC or held-out data are parsed.",
    }


def audit_v4a_lineage(events: pd.DataFrame, archived_oos: pd.DataFrame,
                      config: dict, run_dir: Path) -> dict:
    """Return PASS/INVALID_RUN with permanent evidence; inputs are not mutated.

    events must contain original V6A timestamp_utc/window and score columns,
    plus entry_time_utc, all times already datetime64[ns, UTC]. event_id is
    preserved in evidence when present. Numerical source equality uses fixed
    atol=1e-14, rtol=0 solely for repeated CSV float serialization.
    """
    run_dir = Path(run_dir)
    report = {
        "status": "INVALID_RUN", "errors": [], "source_run_id": None,
        "source_oos_sha256": None, "evidence_paths": [], "sources": {},
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "event_rows": int(len(events)),
        "numerical_source_equality": {"atol": SERIALIZATION_ATOL, "rtol": SERIALIZATION_RTOL,
                                      "purpose": "fixed CSV serialization tolerance; no recalibration"},
        "v4a_fits": 0, "v4a_refits": 0, "v4a_inference_calls": 0,
        "v4a_predictions_regenerated": 0, "v4a_percentiles_recomputed": 0,
        "validation_executions": 0, "test_executions": 0,
    }
    report_path = run_dir / "v4a_lineage_audit_v7a.json"
    try:
        _require(run_dir.is_dir(), "Authorized run directory does not exist")
        oos_source = config["input_sources"]["v4a_archived_oos"]
        metadata_source = config["input_sources"]["v4a_archived_metadata"]
        oos_path = Path(oos_source["path"])
        v4a_root = oos_path.parent.parent.parent
        paths = {
            "archived_oos": oos_path,
            "archived_metadata": Path(metadata_source["path"]),
            "archived_walk_forward": oos_path.parent / "walk_forward_diagnostics_v4a.csv",
            "archived_log": oos_path.parent / "analysis_system_v4a.log",
            "historical_config": v4a_root / "config_v4a.py",
            "historical_runner": v4a_root / "run_diagnostics_v4a.py",
            "historical_target_logic": v4a_root / "trading_logic_v4a.py",
            "historical_dataset_audit": v4a_root / "dataset_v4a_audit.json",
        }
        for name, path in paths.items():
            _require(path.is_file(), f"Missing lineage evidence {path}")
            report["sources"][name] = {"path": str(path), "sha256": _sha256(path)}
        for name, source in (("archived_oos", oos_source), ("archived_metadata", metadata_source)):
            _require(report["sources"][name]["sha256"] == source["sha256"],
                     f"Frozen source hash mismatch: {name}")
        report["source_oos_sha256"] = report["sources"]["archived_oos"]["sha256"]
        metadata = json.loads(paths["archived_metadata"].read_text(encoding="utf-8-sig"))
        report["source_run_id"] = metadata["run_id"]
        _require(metadata["development_only"] is True and metadata["validation_executions"] == 0
                 and metadata["test_executions"] == 0, "Archived V4A run was not DEVELOPMENT-only")
        _require(metadata["horizon_bars"] == 10 and metadata["entry_reference"] == "open[t+1]",
                 "Archived V4A target horizon/reference mismatch")
        _require(metadata["model_fits_executed"] == 14, "Historical V4A fit count mismatch")
        constants = _literal_config(paths["historical_config"])
        required_constants = {"EXPECTED_DEVELOPMENT_ROWS": 49404, "HORIZON_BARS": 10,
                              "WF_MIN_TRAIN_SIZE": 10000, "WF_VALIDATION_SIZE": 6000,
                              "WF_STEP_SIZE": 6000, "WF_MIN_PARTIAL_VALIDATION_SIZE": 3000,
                              "WF_EXPANDING": True, "WF_SHUFFLE": False}
        for name, expected in required_constants.items():
            _require(constants.get(name) == expected, f"Historical V4A constant changed: {name}")
        runner_text = paths["historical_runner"].read_text(encoding="utf-8-sig")
        target_text = paths["historical_target_logic"].read_text(encoding="utf-8-sig")
        # Static source checks: the code is never imported or called.
        for fragment in ('train_end_purged = w["train_end"] - purge',
                         'train = self.dev.iloc[w["train_start"]:train_end_purged].copy()',
                         'val = self.dev.iloc[w["val_start"]:val_end_purged].copy()'):
            _require(fragment in runner_text, "Historical V4A purging source cannot be established")
        for fragment in ('entry_index = int(signal_index) + 1',
                         'final_index = int(signal_index) + horizon',
                         'highs[entry_index:final_index + 1]',
                         'lows[entry_index:final_index + 1]'):
            _require(fragment in target_text, "Historical V4A ten-real-bar target source cannot be established")
        dataset_audit = json.loads(paths["historical_dataset_audit"].read_text(encoding="utf-8-sig"))
        _require(dataset_audit["development_period"]["rows"] == 49404
                 and dataset_audit["horizon_bars"] == 10,
                 "Historical dataset audit disagrees with V4A DEVELOPMENT sequence")
        log_text = paths["archived_log"].read_text(encoding="utf-8-sig")
        _require(metadata["run_id"] in log_text and "DEVELOPMENT: 49404 filas" in log_text,
                 "Archived log does not confirm run identity/DEVELOPMENT rows")
        h1, h1_evidence = _development_timestamp_prefix(v4a_root / "dataset_v4a.csv", 49404, run_dir)
        report["sources"]["development_h1_timestamp_prefix"] = h1_evidence
        report["evidence_paths"].append(h1_evidence["projection_path"])
        _require(h1.iloc[0] == pd.Timestamp(constants["DEVELOPMENT_START"], tz="UTC"),
                 "Historical DEVELOPMENT first timestamp disagrees with config")

        required_events = ["timestamp_utc", "window", "entry_time_utc", "predicted_up_atr",
                           "predicted_down_atr", "train_percentile_up", "train_percentile_down"]
        _require(all(name in events.columns for name in required_events), "Event lineage columns missing")
        _require(len(events) > 0, "No event lineage can be checked")
        for name in ["timestamp_utc", "entry_time_utc"]:
            _require(str(events[name].dtype) == "datetime64[ns, UTC]", f"Event {name} not UTC nanoseconds")
            _require(events[name].notna().all(), f"Event {name} has NaT")
            _require(((events[name] >= DEVELOPMENT_START) & (events[name] < DEVELOPMENT_END)).all(),
                     f"Event {name} outside DEVELOPMENT")
        _require(pd.to_numeric(events["window"]).isin(range(7)).all(), "Event source fold invalid")
        _require(not events.duplicated(["timestamp_utc", "window"]).any(), "Duplicate V6A source event")

        required_archive = ["run_id", "target", "window", "timestamp_utc",
                            "predicted_excursion_atr", "train_percentile"]
        _require(all(name in archived_oos.columns for name in required_archive), "Archived OOS columns missing")
        archive = archived_oos[required_archive].copy()
        archive["timestamp_utc"] = _ns(archive["timestamp_utc"])
        _require(archive["timestamp_utc"].notna().all(), "Archived OOS timestamp missing")
        _require(((archive["timestamp_utc"] >= DEVELOPMENT_START) &
                  (archive["timestamp_utc"] < DEVELOPMENT_END)).all(), "Archived OOS outside DEVELOPMENT")
        _require(set(archive["run_id"]) == {metadata["run_id"]}, "Archived OOS run identity mismatch")
        _require(set(archive["target"]) == set(TARGETS.values()), "Archived target set mismatch")
        _require(not archive.duplicated(["timestamp_utc", "target", "window"]).any(),
                 "Archived OOS timestamp/target/fold duplicate")
        _require(not archive.duplicated(["timestamp_utc", "target"]).any(),
                 "Archived OOS timestamp/target appears in multiple folds")
        values = archive[["predicted_excursion_atr", "train_percentile"]].to_numpy(dtype=float)
        _require(np.isfinite(values).all(), "Archived V4A score/percentile nonfinite")
        _require(archive["train_percentile"].between(0, 1).all(), "Archived V4A percentile outside [0,1]")
        fold_cols = ["run_id", "target", "window", "train_start", "train_end", "oos_start",
                     "oos_end", "train_rows", "oos_rows"]
        wf = pd.read_csv(paths["archived_walk_forward"], usecols=fold_cols)
        _require(len(wf) == 14 and not wf.duplicated(["window", "target"]).any(),
                 "Archived V4A must have two targets and seven unique folds")
        _require(set(wf["run_id"]) == {metadata["run_id"]}, "Archived WF run mismatch")
        for name in ["train_start", "train_end", "oos_start", "oos_end"]:
            wf[name] = _ns(wf[name])
        fold_evidence = []
        for fold in range(7):
            train_end_exclusive = 10000 + fold * 6000
            train_count = train_end_exclusive - 10
            oos_end_exclusive = min(train_end_exclusive + 6000, len(h1)) - 10
            expected_oos = h1.iloc[train_end_exclusive:oos_end_exclusive].reset_index(drop=True)
            last_train_position = train_count - 1
            last_consumed_position = last_train_position + 10
            last_consumed_open = h1.iloc[last_consumed_position]
            label_available = last_consumed_open + pd.Timedelta(hours=1)
            row = {
                "v4a_source_run_id": metadata["run_id"], "v4a_source_fold": fold,
                "train_rows": train_count, "oos_rows_each_target": len(expected_oos),
                "last_train_signal_position": last_train_position,
                "last_train_signal_open_utc": h1.iloc[last_train_position].isoformat(),
                "last_label_consumed_h1_position": last_consumed_position,
                "last_label_consumed_h1_open_utc": last_consumed_open.isoformat(),
                "last_train_label_available_utc": label_available.isoformat(),
                "first_archived_oos_signal_open_utc": expected_oos.iloc[0].isoformat(),
                "real_h1_future_opens_for_last_train_label":
                    [x.isoformat() for x in h1.iloc[last_train_position + 1:last_consumed_position + 1]],
            }
            for target in TARGETS.values():
                records = wf.loc[(wf["window"] == fold) & (wf["target"] == target)]
                _require(len(records) == 1, f"Missing archived WF fold {fold}/{target}")
                record = records.iloc[0]
                _require(int(record["train_rows"]) == train_count and
                         record["train_start"] == h1.iloc[0] and
                         record["train_end"] == h1.iloc[last_train_position],
                         f"Archived TRAIN membership disagrees with historical sequence: {fold}/{target}")
                _require(int(record["oos_rows"]) == len(expected_oos) and
                         record["oos_start"] == expected_oos.iloc[0] and
                         record["oos_end"] == expected_oos.iloc[-1],
                         f"Archived OOS boundary disagrees with historical sequence: {fold}/{target}")
                actual = archive.loc[(archive["window"] == fold) & (archive["target"] == target),
                                     "timestamp_utc"].sort_values().reset_index(drop=True)
                _require(actual.equals(expected_oos), f"Archived OOS row sequence mismatch: {fold}/{target}")
            subset = events.loc[events["window"] == fold]
            signal_close = subset["timestamp_utc"] + pd.Timedelta(hours=1)
            _require((label_available <= signal_close).all(),
                     f"V4A last TRAIN label unavailable at event signal close in fold {fold}")
            _require((label_available <= subset["entry_time_utc"]).all(),
                     f"V4A last TRAIN label unavailable at event entry in fold {fold}")
            # Record, without adding a gate, whether availability already held
            # at the first archived signal open. The protocol's actual checks
            # above concern each consumed event's signal close and entry.
            row["label_available_at_first_archived_oos_signal_open"] = bool(
                label_available <= expected_oos.iloc[0])
            row["eligible_event_count"] = int(len(subset))
            row["all_events_label_available_at_signal_close_and_entry"] = True
            fold_evidence.append(row)
        report["folds"] = fold_evidence
        report["score_matches"] = {}
        for side, target in TARGETS.items():
            original = archive.loc[archive["target"] == target,
                                   ["timestamp_utc", "window", "predicted_excursion_atr", "train_percentile"]]
            matched = events[required_events].merge(original, on=["timestamp_utc", "window"],
                                                    how="left", validate="one_to_one", indicator=True)
            _require((matched["_merge"] == "both").all(), f"Missing same-fold archived {side} source")
            for event_name, source_name in [(f"predicted_{side}_atr", "predicted_excursion_atr"),
                                            (f"train_percentile_{side}", "train_percentile")]:
                event_values = matched[event_name].to_numpy(dtype=float)
                source_values = matched[source_name].to_numpy(dtype=float)
                _require(np.isfinite(event_values).all(), f"Event {event_name} is nonfinite")
                max_difference = float(np.max(np.abs(event_values - source_values)))
                report["score_matches"][event_name] = {"rows": len(matched), "max_absolute_difference": max_difference}
                _require(np.isfinite(event_values).all() and np.allclose(event_values, source_values,
                         atol=SERIALIZATION_ATOL, rtol=SERIALIZATION_RTOL),
                         f"Frozen per-event {event_name} differs from archived OOS (max abs {max_difference})")
        event_columns = (["event_id"] if "event_id" in events.columns else []) + ["timestamp_utc", "entry_time_utc", "window"]
        event_evidence = events[event_columns].copy().rename(columns={"window": "v4a_source_fold"})
        event_evidence["v4a_source_run_id"] = metadata["run_id"]
        event_evidence["v4a_oos_source_sha256"] = report["source_oos_sha256"]
        available_by_fold = {x["v4a_source_fold"]: x["last_train_label_available_utc"] for x in fold_evidence}
        event_evidence["v4a_last_train_label_available_utc"] = event_evidence["v4a_source_fold"].map(available_by_fold)
        event_path = run_dir / "v4a_event_lineage_v7a.csv"
        event_evidence.to_csv(event_path, index=False)
        folds_path = run_dir / "v4a_fold_lineage_v7a.json"
        folds_path.write_text(json.dumps(fold_evidence, indent=2, ensure_ascii=False), encoding="utf-8")
        report["evidence_paths"].extend([str(event_path), str(folds_path)])
        report["status"] = "PASS"
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["evidence_paths"].append(str(report_path))
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return report
