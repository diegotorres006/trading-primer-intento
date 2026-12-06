"""V7A-PROPOSAL-02 OOS diagnostics; no training or threshold fitting.

Only callers may load data. This module has no executable entry point, model
imports, data loading at import time, or model/prediction regeneration.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


YEARS = (2019, 2020, 2021, 2022, 2023)
TARGET = "target_post_breakout_edge_atr"
SCORE = "predicted_edge_atr"
PERCENTILE = "quality_train_percentile"
REQUIRED = (
    "event_id", "run_id", "v7a_fold", "oos_year", TARGET, SCORE,
    PERCENTILE, "quality_q90", "high_expansion", "train_target_mean",
    "post_mfe_atr", "post_mae_atr", "final_return_atr",
    "first_1atr_outcome", "breakout_direction",
)


class MetricsIntegrityError(ValueError):
    """Invalid input/configuration: caller must retain the run as INVALID_RUN."""


def _native(value: Any) -> Any:
    """Strict JSON representation: undefined values are null, never NaN."""
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _finite(value: Any) -> bool:
    return value is not None and bool(np.isfinite(value))


def _gt(value: Any, threshold: float = 0.0) -> bool:
    return _finite(value) and value > threshold


def _ge(value: Any, threshold: float) -> bool:
    return _finite(value) and value >= threshold


def _mean(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if len(values) and np.isfinite(values).all() else None


def _difference(first: Any, second: Any) -> float | None:
    return float(first - second) if _finite(first) and _finite(second) else None


def _correlation(x: np.ndarray, y: np.ndarray, kind: str) -> float | None:
    if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None
    # scipy Spearman uses average ranks for tied observations; no p-values used.
    result = spearmanr(x, y) if kind == "spearman" else pearsonr(x, y)
    return float(result.statistic) if np.isfinite(result.statistic) else None


def _distribution(frame: pd.DataFrame) -> dict[str, Any]:
    values = frame[TARGET].to_numpy(dtype=np.float64)
    n = len(values)
    if n:
        p10, median, p90 = np.quantile(values, [0.1, 0.5, 0.9], method="linear")
    else:
        p10 = median = p90 = None
    final = frame["final_return_atr"].to_numpy(dtype=np.float64)
    outcomes = frame["first_1atr_outcome"].fillna("<MISSING>").astype(str).value_counts(dropna=False)
    return {
        "n": n,
        "mean_target_atr": _mean(values),
        "median_target_atr": median,
        "p10_target_atr": p10,
        "p90_target_atr": p90,
        "dominance": float(np.mean(values > 0)) if n else None,
        "mean_mfe_atr": _mean(frame["post_mfe_atr"].to_numpy(dtype=np.float64)),
        "mean_mae_atr": _mean(frame["post_mae_atr"].to_numpy(dtype=np.float64)),
        "mean_final_return_atr": _mean(final),
        "final_return_finite_n": int(np.isfinite(final).sum()),
        "first_1atr_outcome_counts": {str(k): int(v) for k, v in outcomes.items()},
        "first_1atr_outcome_fractions": {str(k): float(v / n) for k, v in outcomes.items()} if n else {},
    }


def _bins(frame: pd.DataFrame) -> list[dict[str, Any]]:
    # Explicit decimal boundaries avoid floor(10*p) introducing boundary drift.
    edges = np.array([i / 10 for i in range(11)], dtype=np.float64)
    labels = np.minimum(np.searchsorted(edges, frame[PERCENTILE].to_numpy(), side="right") - 1, 9)
    rows = []
    for index in range(10):
        subset = frame.loc[labels == index]
        item = _distribution(subset)
        rows.append({
            "bin_index": index,
            "lower_inclusive": float(edges[index]),
            "upper": float(edges[index + 1]),
            "upper_inclusive": index == 9,
            **item,
        })
    return rows


def _group(frame: pd.DataFrame) -> dict[str, Any]:
    y = frame[TARGET].to_numpy(dtype=np.float64)
    score = frame[SCORE].to_numpy(dtype=np.float64)
    constant = frame["train_target_mean"].to_numpy(dtype=np.float64)
    q90 = frame.loc[frame["quality_q90"]]
    q10 = frame.loc[frame[PERCENTILE] <= 0.10]
    baseline = _distribution(frame)
    selected = _distribution(q90)
    bottom = _distribution(q10)
    err = score - y
    base_err = constant - y
    sum_sq_total = float(np.sum(np.square(y - np.mean(y)))) if len(y) else 0.0
    deciles = _bins(frame)
    decile_means = [row["mean_target_atr"] for row in deciles]
    all_deciles_finite = all(_finite(v) for v in decile_means)
    paired = [(a, b) for a, b in zip(decile_means[:-1], decile_means[1:]) if _finite(a) and _finite(b)]
    edge = selected["mean_target_atr"]
    uplift = _difference(edge, baseline["mean_target_atr"])
    rho = _correlation(score, y, "spearman")
    return {
        "n_oos": len(frame),
        "n_q90": len(q90),
        "selection_rate": float(len(q90) / len(frame)) if len(frame) else None,
        "spearman": rho,
        "pearson": _correlation(score, y, "pearson"),
        "mean_target_baseline_atr": baseline["mean_target_atr"],
        "mean_target_q90_atr": edge,
        "median_target_q90_atr": selected["median_target_atr"],
        "dominance_q90": selected["dominance"],
        "uplift_q90_atr": uplift,
        "spearman_positive": _gt(rho),
        "edge_and_uplift_positive": _gt(edge) and _gt(uplift),
        "mae_atr": float(np.mean(np.abs(err))) if len(y) else None,
        "rmse_atr": float(np.sqrt(np.mean(np.square(err)))) if len(y) else None,
        "r2": float(1.0 - np.sum(np.square(err)) / sum_sq_total) if len(y) >= 2 and sum_sq_total > 0 else None,
        "train_mean_baseline_mae_atr": float(np.mean(np.abs(base_err))) if len(y) else None,
        "train_mean_baseline_rmse_atr": float(np.sqrt(np.mean(np.square(base_err)))) if len(y) else None,
        "baseline": baseline,
        "q90": selected,
        "q10": bottom,
        "q90_minus_q10_mean_target_atr": _difference(edge, bottom["mean_target_atr"]),
        "percentile_bins": deciles,
        "bin_monotonicity": {
            "all_ten_bins_defined": all_deciles_finite,
            "all_ten_mean_targets_nondecreasing": bool(all(b >= a for a, b in paired)) if all_deciles_finite else None,
            "defined_adjacent_pairs": len(paired),
            "nondecreasing_adjacent_pairs": sum(b >= a for a, b in paired),
            "spearman_bin_index_mean_target": _correlation(np.arange(10, dtype=float), np.asarray(decile_means, dtype=float), "spearman") if all_deciles_finite else None,
        },
    }


def _bool_column(series: pd.Series, name: str) -> pd.Series:
    # Robust to CSV readback, while never interpreting the string 'False' as true.
    def convert(value: Any) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (float, int, np.integer, np.floating)) and np.isfinite(value) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "0", "1"):
            return value.strip().lower() in ("true", "1")
        raise MetricsIntegrityError(f"Invalid boolean in {name}: {value!r}")
    return series.map(convert).astype(bool)


def _assert_frozen_config(config: dict[str, Any]) -> None:
    expected = {
        "G1": {"min_oos_rows": 20000, "min_quality_q90_rows": 1000, "min_quality_q90_rows_each_year": 100},
        "G2": {"min_pooled_spearman": 0.1},
        "G3": {"min_pooled_quality_q90_mean_target_atr": 0.2},
        "G4": {"min_pooled_quality_q90_dominance": 0.55},
        "G5": {"min_pooled_quality_q90_uplift_atr": 0.2},
        "G6": {"year_spearman_strictly_greater_than": 0.0, "min_positive_years": 4, "total_years": 5},
        "G7": {"year_quality_q90_mean_target_strictly_greater_than": 0.0, "year_uplift_strictly_greater_than": 0.0, "conditions_simultaneous": True, "min_positive_years": 4, "total_years": 5},
        "G8": {"year_quality_q90_mean_target_strictly_greater_than": 0.0, "year_uplift_strictly_greater_than": 0.0, "conditions_simultaneous": True, "min_positive_years": 4, "total_years": 5, "additional_magnitude_threshold": None, "dominance_threshold": None, "sample_size_threshold": None},
    }
    if config.get("revision") != "V7A-PROPOSAL-02" or config.get("protocol_sha256") != "978c5a4115f13437ae9d20f2cb80fc6e46adb000566358d49c21981e0f3d584f":
        raise MetricsIntegrityError("Unexpected frozen protocol revision/hash")
    if config.get("all_gates_required") is not True:
        raise MetricsIntegrityError("All eight gates must be required")
    for gate_id, fields in expected.items():
        for key, value in fields.items():
            if key not in config.get("gates", {}).get(gate_id, {}) or config["gates"][gate_id][key] != value:
                raise MetricsIntegrityError(f"Frozen gate mismatch: {gate_id}.{key}")
    selection = config.get("quality_selection", {})
    if selection.get("percentile") != 0.90 or selection.get("comparison") != ">=" or selection.get("recompute_on_oos") is not False or selection.get("recompute_within_high_expansion") is not False:
        raise MetricsIntegrityError("Frozen q90 selection mismatch")
    folds = config.get("walk_forward", {}).get("folds", [])
    if [(f["v7a_fold"], f["oos_year"]) for f in folds] != list(enumerate(YEARS)):
        raise MetricsIntegrityError("Frozen five annual folds mismatch")
    if config.get("walk_forward", {}).get("min_oos_each_fold") != 2000:
        raise MetricsIntegrityError("Frozen per-fold OOS minimum mismatch")


def _validate(oos: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    _assert_frozen_config(config)
    missing = sorted(set(REQUIRED) - set(oos.columns))
    if missing:
        raise MetricsIntegrityError(f"Missing OOS columns: {missing}")
    frame = oos.copy()
    if frame["event_id"].isna().any() or frame["event_id"].duplicated().any():
        raise MetricsIntegrityError("Missing or duplicate OOS event_id")
    if frame["run_id"].isna().any() or (len(frame) and frame["run_id"].nunique() != 1):
        raise MetricsIntegrityError("OOS must contain exactly one nonmissing run_id")
    numeric = ["v7a_fold", "oos_year", TARGET, SCORE, PERCENTILE, "train_target_mean", "post_mfe_atr", "post_mae_atr"]
    for name in numeric:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name].to_numpy(dtype=float)).all():
            raise MetricsIntegrityError(f"Nonfinite essential OOS field: {name}")
    for name in ("oos_year", "v7a_fold"):
        if (frame[name] != np.floor(frame[name])).any():
            raise MetricsIntegrityError(f"Noninteger field: {name}")
        frame[name] = frame[name].astype(int)
    if not frame["oos_year"].isin(YEARS).all():
        raise MetricsIntegrityError("Forbidden or unexpected OOS year; only DEVELOPMENT 2019-2023 is permitted")
    if not (frame["v7a_fold"] == frame["oos_year"] - 2019).all():
        raise MetricsIntegrityError("OOS fold/year mapping mismatch")
    if not frame["breakout_direction"].isin(["LONG", "SHORT"]).all():
        raise MetricsIntegrityError("Unexpected breakout direction")
    frame["final_return_atr"] = pd.to_numeric(frame["final_return_atr"], errors="raise")
    frame["quality_q90"] = _bool_column(frame["quality_q90"], "quality_q90")
    frame["high_expansion"] = _bool_column(frame["high_expansion"], "high_expansion")
    if not frame[PERCENTILE].between(0, 1, inclusive="both").all():
        raise MetricsIntegrityError("Quality TRAIN percentile outside [0,1]")
    if not (frame["quality_q90"] == (frame[PERCENTILE] >= 0.90)).all():
        raise MetricsIntegrityError("Stored quality q90 flag disagrees with frozen >=0.90")
    if not np.allclose(frame[TARGET], frame["post_mfe_atr"] - frame["post_mae_atr"], atol=1e-10, rtol=1e-10):
        raise MetricsIntegrityError("OOS target identity does not match frozen V6A MFE-MAE")
    if {"train_percentile_up", "train_percentile_down"}.issubset(frame.columns):
        expansion = frame[["train_percentile_up", "train_percentile_down"]].to_numpy(dtype=float)
        if not np.isfinite(expansion).all() or ((expansion < 0) | (expansion > 1)).any():
            raise MetricsIntegrityError("Invalid archived V4A percentiles")
        if not (frame["high_expansion"] == (np.max(expansion, axis=1) >= 0.90)).all():
            raise MetricsIntegrityError("Stored high-expansion flag disagrees with frozen V4A threshold")
    for fold_id, fold_frame in frame.groupby("v7a_fold", sort=True):
        if fold_frame["train_target_mean"].nunique() != 1:
            raise MetricsIntegrityError(f"TRAIN-mean predictor varies within fold {fold_id}")
    return frame


def evaluate_oos(oos: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Recalculate all diagnostics and G1-G8 only from supplied saved OOS rows.

    Does not calibrate scores, drop rows, fit models, or infer authorization.
    Prior causal/source audits and TRAIN-size audits remain the runner's duty.
    Malformed OOS/config produces INVALID_RUN; missing sample produces
    INSUFFICIENT_DATA; valid nonpassing performance produces REJECTED.
    """
    try:
        frame = _validate(oos, config)
    except (MetricsIntegrityError, ValueError, TypeError, KeyError) as exc:
        return {
            "protocol_revision": "V7A-PROPOSAL-02",
            "final_status": "INVALID_RUN",
            "integrity_passed": False,
            "integrity_errors": [str(exc)],
            "pooled": None,
            "annual": [],
            "high_expansion": {"pooled": None, "annual": []},
            "macro_descriptive": None,
            "gates": {f"G{i}": {"passed": False, "evaluated": False, "reason": "OOS/config integrity failed"} for i in range(1, 9)},
        }

    pooled = _group(frame)
    annual = [{"oos_year": y, "v7a_fold": y - 2019, **_group(frame.loc[frame["oos_year"] == y])} for y in YEARS]
    high = frame.loc[frame["high_expansion"]]
    high_pooled = _group(high)
    high_annual = [{"oos_year": y, "v7a_fold": y - 2019, **_group(high.loc[high["oos_year"] == y])} for y in YEARS]
    positive_rho = sum(row["spearman_positive"] for row in annual)
    positive_primary = sum(row["edge_and_uplift_positive"] for row in annual)
    positive_high = sum(row["edge_and_uplift_positive"] for row in high_annual)
    sizes_ok = pooled["n_oos"] >= 20000 and pooled["n_q90"] >= 1000 and all(row["n_q90"] >= 100 for row in annual)
    specs = config["gates"]
    gates = {
        "G1": {"passed": sizes_ok, "observed": {"n_oos": pooled["n_oos"], "n_q90": pooled["n_q90"], "n_q90_each_year": {str(row["oos_year"]): row["n_q90"] for row in annual}}, "requirement": specs["G1"]},
        "G2": {"passed": _ge(pooled["spearman"], 0.1), "observed": pooled["spearman"], "requirement": specs["G2"]},
        "G3": {"passed": _ge(pooled["mean_target_q90_atr"], 0.2), "observed": pooled["mean_target_q90_atr"], "requirement": specs["G3"]},
        "G4": {"passed": _ge(pooled["dominance_q90"], 0.55), "observed": pooled["dominance_q90"], "requirement": specs["G4"]},
        "G5": {"passed": _ge(pooled["uplift_q90_atr"], 0.2), "observed": pooled["uplift_q90_atr"], "requirement": specs["G5"]},
        "G6": {"passed": positive_rho >= 4, "observed": positive_rho, "positive_years": [r["oos_year"] for r in annual if r["spearman_positive"]], "requirement": specs["G6"]},
        "G7": {"passed": positive_primary >= 4, "observed": positive_primary, "positive_years": [r["oos_year"] for r in annual if r["edge_and_uplift_positive"]], "requirement": specs["G7"]},
        "G8": {"passed": positive_high >= 4, "observed": positive_high, "positive_years": [r["oos_year"] for r in high_annual if r["edge_and_uplift_positive"]], "requirement": specs["G8"]},
    }
    for gate in gates.values():
        gate["evaluated"] = True
    operational_oos_ok = all(row["n_oos"] >= 2000 for row in annual)
    if not sizes_ok or not operational_oos_ok:
        status = "INSUFFICIENT_DATA"
    elif all(gate["passed"] for gate in gates.values()):
        status = "APPROVED_DIAGNOSTIC"
    else:
        status = "REJECTED"
    macro_edge = [r["mean_target_q90_atr"] for r in annual]
    macro_uplift = [r["uplift_q90_atr"] for r in annual]
    result = {
        "protocol_revision": "V7A-PROPOSAL-02",
        "protocol_sha256": config["protocol_sha256"],
        "run_id": str(frame["run_id"].iloc[0]) if len(frame) else None,
        "final_status": status,
        "integrity_passed": True,
        "integrity_errors": [],
        "scope": "DEVELOPMENT OOS 2019-2023; all eligible confirmed breakouts",
        "pooled": pooled,
        "annual": annual,
        "high_expansion": {"pooled": high_pooled, "annual": high_annual},
        "macro_descriptive": {
            "years": list(YEARS), "year_weight": 0.2, "approval_gate": False,
            "macro_mean_edge_q90_atr": float(sum(macro_edge) / 5) if all(_finite(v) for v in macro_edge) else None,
            "macro_uplift_q90_atr": float(sum(macro_uplift) / 5) if all(_finite(v) for v in macro_uplift) else None,
        },
        "direction_descriptive": {d: {"pooled": _group(frame.loc[frame["breakout_direction"] == d]), "annual": [{"oos_year": y, "v7a_fold": y - 2019, **_group(frame.loc[(frame["breakout_direction"] == d) & (frame["oos_year"] == y)])} for y in YEARS]} for d in ("LONG", "SHORT")},
        "gates": gates,
        "all_gates_passed": all(gate["passed"] for gate in gates.values()),
        "failed_gates": [key for key, gate in gates.items() if not gate["passed"]],
        "operational_oos_minimum_each_year_passed": operational_oos_ok,
        "status_note": "APPROVED_DIAGNOSTIC additionally requires the runner's completed causal, source, temporal and TRAIN-size audits. No status authorizes another stage.",
        "descriptive_notes": {
            "dominance": "target>0; zero target is not favorable",
            "high_expansion_baseline": "all eligible high-expansion events in each year, including selected q90",
            "macro": "equal 1/5 year weights; undefined year makes corresponding macro undefined",
            "edge": "MFE-MAE diagnostic in ATR; not executable P&L; overlapping events are not independent trades",
            "deciles": "TRAIN-percentile bins [0,0.1),...,[0.9,1]; quality q90>=0.9 and bottom q10<=0.1 retain exact tie rules",
            "final_return": "mean undefined if any nonfinite entry; finite coverage and raw first-passage category counts retained",
        },
    }
    return _native(result)


def _flat_record(record: dict[str, Any]) -> dict[str, Any]:
    """Retain nested descriptive fields as explicit JSON columns, not Python repr."""
    return {key: json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) if isinstance(value, (dict, list)) else value for key, value in record.items()}


def export_metrics(oos: pd.DataFrame, config: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
    """Write metrics from caller-supplied OOS (normally a CSV readback).

    Leaves model files, metadata, source audits, logs, and manifests to caller.
    Exclusive creation prevents accidental overwriting of existing diagnostics.
    """
    result = evaluate_oos(oos, config)
    directory = Path(run_dir).resolve()
    allowed = Path(r"C:\cTraderLogs").resolve()
    if not directory.is_relative_to(allowed):
        raise MetricsIntegrityError("Metrics outputs must remain inside C:\\cTraderLogs")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "summary_v7a.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    annual_rows = [_flat_record(row) for row in result["annual"]]
    pd.DataFrame(annual_rows).to_csv(directory / "walk_forward_diagnostics_v7a.csv", index=False, mode="x", float_format="%.17g")
    quality_rows = []
    bin_rows = []
    if result["pooled"] is not None:
        scopes = {
            "primary": {"pooled": result["pooled"], "annual": result["annual"]},
            "high_expansion": result["high_expansion"],
            **{f"direction_{key}": value for key, value in result["direction_descriptive"].items()},
        }
        for scope, scoped in scopes.items():
            groups = [("pooled", scoped["pooled"])] + [(str(row["oos_year"]), row) for row in scoped["annual"]]
            for period, group in groups:
                quality_rows.append(_flat_record({"scope": scope, "period": period, **{k: v for k, v in group.items() if k != "percentile_bins"}}))
                for row in group["percentile_bins"]:
                    bin_rows.append(_flat_record({"scope": scope, "period": period, **row}))
    pd.DataFrame(quality_rows).to_csv(directory / "quality_selection_diagnostics_v7a.csv", index=False, mode="x", float_format="%.17g")
    pd.DataFrame(bin_rows).to_csv(directory / "train_percentile_bins_v7a.csv", index=False, mode="x", float_format="%.17g")
    pd.DataFrame([_flat_record({"gate": key, **value}) for key, value in result["gates"].items()]).to_csv(directory / "gates_v7a.csv", index=False, mode="x", float_format="%.17g")
    return result
