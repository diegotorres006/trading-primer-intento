"""Read-only scientific verification of saved outputs, then write the final report.

Does not import or execute any feature, model or fitting module.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RUN = Path(json.loads((BASE / "audit/current_authorized_run.json").read_text())["run_dir"])
TARGET = "target_post_breakout_edge_atr"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stat(frame):
    selected = frame.loc[frame.quality_train_percentile.ge(0.90)]
    y = frame[TARGET]
    rho = frame.predicted_edge_atr.rank(method="average").corr(y.rank(method="average"))
    mean = selected[TARGET].mean()
    baseline = y.mean()
    return {"n_oos": len(frame), "n_q90": len(selected), "spearman": float(rho), "mean_target_baseline_atr": float(baseline), "mean_target_q90_atr": float(mean), "dominance_q90": float(selected[TARGET].gt(0).mean()), "uplift_q90_atr": float(mean-baseline)}


def compare(values, official):
    for key, value in values.items():
        assert np.isclose(value, official[key], atol=1e-12, rtol=1e-12), (key, value, official[key])


def f(value, digits=6):
    if value is None or not math.isfinite(float(value)):
        return "ND"
    return f"{value:.{digits}f}"


def main():
    summary = read_json(RUN / "summary_v7a.json")
    metadata = read_json(RUN / "execution_metadata_v7a.json")
    audit = read_json(RUN / "data_audit_v7a.json")
    config = read_json(BASE / "config_v7a.json")
    manifest = read_json(RUN / "manifest_sha256.json")
    assert summary["final_status"] == metadata["status"]
    assert audit["status"] == "PASS"
    assert metadata["model_fits_started"] == metadata["model_fits_completed"] == 5
    assert all(metadata[key] == 0 for key in ["v4a_model_executions", "validation_executions", "test_executions", "v7b_executions"])
    for relative, digest in manifest["artifacts"].items():
        assert sha(RUN / relative) == digest, relative
    before = read_json(RUN / "source_hashes_before.json")
    after = read_json(RUN / "source_hashes_after.json")
    assert after["unchanged"] and before == after["sha256"]
    assert sha(BASE / "FROZEN_PROTOCOL_V7A.md") == config["protocol_sha256"] == "978c5a4115f13437ae9d20f2cb80fc6e46adb000566358d49c21981e0f3d584f"
    log = (RUN / "analysis_system_v7a.log").read_text(encoding="utf-8")
    assert log.count("FIT START |") == log.count("FIT END |") == log.count("trees=200") == 5
    assert log.index("ALL PRE-FIT AUDITS PASS") < log.index("FIT START |")
    assert len(list((RUN / "models").glob("*.ubj"))) == 5
    for path in sorted((RUN / "models").glob("*_booster_config.json")):
        booster = read_json(path)
        assert int(booster["learner"]["gradient_booster"]["gbtree_model_param"]["num_trees"]) == 200
        assert int(booster["learner"]["learner_model_param"]["num_feature"]) == 21
    lineage = audit["v4a_lineage"]
    assert lineage["status"] == "PASS"
    prefix = lineage["sources"]["development_h1_timestamp_prefix"]
    digest = hashlib.sha256()
    remaining = prefix["bytes_consumed"]
    with Path(prefix["path"]).open("rb") as stream:
        while remaining:
            block = stream.read(min(1024*1024, remaining))
            assert block
            digest.update(block)
            remaining -= len(block)
    assert digest.hexdigest() == prefix["development_prefix_sha256"]
    oos = pd.read_csv(RUN / "oos_predictions_v7a.csv", float_precision="round_trip")
    labels = pd.read_csv(RUN / "event_labels_and_source_audit_v7a.csv", float_precision="round_trip")
    splits = pd.read_csv(RUN / "split_manifest_v7a.csv")
    assert not oos.event_id.duplicated().any()
    assert (oos.quality_q90 == oos.quality_train_percentile.ge(0.90)).all()
    joined = oos.merge(labels[["event_id", TARGET, "high_expansion"]], on="event_id", suffixes=("", "_source"), validate="one_to_one")
    assert len(joined) == len(oos)
    assert np.array_equal(joined[TARGET], joined[TARGET+"_source"])
    assert (joined.high_expansion == joined.high_expansion_source).all()
    for col in ["timestamp_utc", "breakout_time_utc", "entry_time_utc", "horizon_end_utc", "max_historical_source_available_utc"]:
        oos[col] = pd.to_datetime(oos[col], utc=True)
        assert (oos[col] < pd.Timestamp("2024-01-01", tz="UTC")).all()
    assert (oos.entry_time_utc == oos.breakout_time_utc + pd.Timedelta(minutes=1)).all()
    assert (oos.max_historical_source_available_utc <= oos.entry_time_utc).all()
    pooled = stat(oos)
    compare(pooled, summary["pooled"])
    annual, high_annual = [], []
    for index, year in enumerate(range(2019,2024)):
        frame = oos.loc[oos.oos_year.eq(year)]
        train = pd.read_csv(RUN / f"train_predictions_v7a_fold_{index}.csv", float_precision="round_trip")
        expected_percentile = np.searchsorted(np.sort(train.predicted_edge_atr), frame.predicted_edge_atr, side="right") / len(train)
        assert np.array_equal(expected_percentile, frame.quality_train_percentile)
        assert np.isclose(frame.train_target_mean.iloc[0], train[TARGET].mean(), atol=1e-12, rtol=1e-12)
        stored_train = splits.loc[splits.v7a_fold.eq(index) & splits.role.eq("TRAIN")]
        stored_oos = splits.loc[splits.v7a_fold.eq(index) & splits.role.eq("OOS")]
        assert set(train.event_id) == set(stored_train.event_id)
        assert set(frame.event_id) == set(stored_oos.event_id)
        S = pd.Timestamp(f"{year}-01-01", tz="UTC")
        E = pd.Timestamp(f"{year+1}-01-01", tz="UTC")
        assert (pd.to_datetime(train.horizon_end_utc, utc=True) <= S).all()
        assert (frame.entry_time_utc >= S).all() and (frame.entry_time_utc < E).all() and (frame.horizon_end_utc <= E).all()
        primary = stat(frame)
        high = stat(frame.loc[frame.high_expansion])
        compare(primary, summary["annual"][index])
        compare(high, summary["high_expansion"]["annual"][index])
        annual.append(primary)
        high_annual.append(high)
    compare(stat(oos.loc[oos.high_expansion]), summary["high_expansion"]["pooled"])
    positive_both = lambda r: r["mean_target_q90_atr"] > 0 and r["uplift_q90_atr"] > 0
    gates = {
        "G1": pooled["n_oos"] >= 20000 and pooled["n_q90"] >= 1000 and all(r["n_q90"] >= 100 for r in annual),
        "G2": pooled["spearman"] >= 0.1,
        "G3": pooled["mean_target_q90_atr"] >= 0.2,
        "G4": pooled["dominance_q90"] >= 0.55,
        "G5": pooled["uplift_q90_atr"] >= 0.2,
        "G6": sum(r["spearman"] > 0 for r in annual) >= 4,
        "G7": sum(positive_both(r) for r in annual) >= 4,
        "G8": sum(positive_both(r) for r in high_annual) >= 4,
    }
    assert gates == {k: g["passed"] for k,g in summary["gates"].items()}
    macro = {"macro_mean_edge_q90_atr": sum(r["mean_target_q90_atr"] for r in annual)/5, "macro_uplift_q90_atr": sum(r["uplift_q90_atr"] for r in annual)/5}
    compare(macro, summary["macro_descriptive"])
    wf_csv = pd.read_csv(RUN / "walk_forward_diagnostics_v7a.csv", float_precision="round_trip")
    for i, row in wf_csv.iterrows():
        compare(annual[i], row.to_dict())
    importance = pd.read_csv(RUN / "feature_importance_v7a.csv", float_precision="round_trip")
    assert len(importance) == 105 and importance.groupby("v7a_fold").size().eq(21).all()
    ranking = importance.groupby("feature").agg(mean_normalized_gain=("normalized_gain", "mean"), mean_gain=("gain", "mean")).sort_values("mean_normalized_gain", ascending=False).reset_index()
    ranking["rank"] = range(1,22)
    ranking["mean_normalized_gain_percent"] = 100 * ranking.mean_normalized_gain
    ranking.to_csv(RUN / "feature_importance_summary_v7a.csv", index=False, float_format="%.17g")
    verification = {"status": "PASS", "verified_at_utc": datetime.now(timezone.utc).isoformat(), "method": "Independent arithmetic and average-rank correlation from persisted OOS, not metrics_v7a; no fit or inference", "gates_recalculated": gates, "pooled": pooled, "macro": macro, "checks": ["All existing artifact hashes", "Frozen protocol/config/source hashes before and after", "DEVELOPMENT H1 timestamp-source byte-prefix hash", "Five fit pairs in log, five models, 200 trees and 21 features each", "All causal audits passed before first fit", "Target/selection lineage, saved TRAIN ECDF and split membership", "No signal/entry/outcome horizon at or beyond 2024", "Pooled/annual/high-expansion/CSV/macro agreement"], "v7a_additional_fits": 0, "validation_executions": 0, "test_executions": 0, "v7b_executions": 0}
    (RUN / "final_verification_v7a.json").write_text(json.dumps(verification,indent=2,ensure_ascii=False),encoding="utf-8")

    lines = ["# Informe final V7A-PROPOSAL-02", "", f"**Dictamen: {summary['final_status']}. Pasan G1 y G6; fallan G2, G3, G4, G5, G7 y G8.**", "", "La regresión de calidad no identifica continuación favorable bajo el protocolo congelado: Spearman pooled cercano a cero y edge q90 inferior al baseline. El resultado permanece negativo sin cambios posteriores de selección, features, modelo o gates.", "", "## Ejecución y auditorías", "", f"Run ID: `{summary['run_id']}`. Corrida preparada/autorizada el 13-sep-2026 y ejecutada el 14-sep-2026; se retomaron los archivos completos existentes después del rate limit, sin reiniciar el diseño.", "", f"Protocolo oficial SHA256: `{config['protocol_sha256']}`.", "", "- Auditorías completas PASS antes del primer fit, incluidas 11 pruebas sintéticas de fórmulas, invariancia futura, reflexión LONG/SHORT, faltantes de minutos y límites de acceso.", "- 36.432 confirmaciones fuente; 162 excluidas únicamente por la regla de entry distinta de breakout+1 minuto; 36.270 elegibles.", "- Las 21 features conservaron NaN históricos según el protocolo; no se eliminaron filas por sus valores o outcomes.", "- Exactamente 5 fits XGBRegressor, 200 árboles por fit, parámetros idénticos en las cinco ventanas, sin búsqueda, early stopping o refit final.", "- Linaje de scores y percentiles archivados V4A acreditado por evento/fold y por cierre real del último label TRAIN. Cero ejecuciones V4A.", "- G1–G8 y macro-promedios recalculados desde OOS guardado y comprobados independientemente. ECDF reconstruida desde los cinco CSV TRAIN, sin usar percentiles OOS.", "- VALIDATION 2024, TEST 2025–2026 y V7B: cero ejecuciones.", "", "## Gates oficiales", "", "| Gate | Exigido | Observado | Resultado |", "|---|---|---|---|"]
    descriptions = {
        "G1": ("OOS>=20.000; q90>=1.000; q90>=100/año", "28.624 OOS; 2.625 q90; mínimo anual 442"),
        "G2": ("Spearman pooled>=0,10", f(pooled["spearman"])),
        "G3": ("Edge q90>=+0,20 ATR", f(pooled["mean_target_q90_atr"])+" ATR"),
        "G4": ("Dominancia q90>=55%", f(100*pooled["dominance_q90"],4)+"%"),
        "G5": ("Uplift q90>=+0,20 ATR", f(pooled["uplift_q90_atr"])+" ATR"),
        "G6": ("Spearman positivo>=4/5 años", "4/5: 2019, 2020, 2021, 2022"),
        "G7": ("Edge q90>0 y uplift>0 simultáneamente>=4/5 años", "1/5: 2023"),
        "G8": ("Ambas condiciones positivas en high-expansion>=4/5 años", "1/5: 2021"),
    }
    for key, (required, observed) in descriptions.items():
        lines.append(f"| {key} | {required} | {observed} | {'PASA' if gates[key] else 'FALLA'} |")
    lines += ["", "## Métricas pooled", "", "Todos los edges, errores y uplifts están expresados en ATR; uplift es diferencia absoluta respecto al baseline del mismo universo.", "", "| Métrica | Primario | V4A high-expansion |", "|---|---:|---:|"]
    other = summary["high_expansion"]["pooled"]
    for label, key in [("Eventos OOS", "n_oos"),("Seleccionados V7A q90", "n_q90"),("Tasa de selección", "selection_rate"),("Spearman", "spearman"),("Pearson", "pearson"),("Edge baseline", "mean_target_baseline_atr"),("Edge q90", "mean_target_q90_atr"),("Mediana edge q90", "median_target_q90_atr"),("Dominancia q90", "dominance_q90"),("Uplift q90", "uplift_q90_atr"),("MAE modelo", "mae_atr"),("RMSE modelo", "rmse_atr"),("R²", "r2"),("MAE baseline media TRAIN", "train_mean_baseline_mae_atr"),("RMSE baseline media TRAIN", "train_mean_baseline_rmse_atr")]:
        fmt = lambda v: str(v) if key in ["n_oos","n_q90"] else f(v*100,4)+"%" if key in ["selection_rate","dominance_q90"] else f(v)
        lines.append(f"| {label} | {fmt(summary['pooled'][key])} | {fmt(other[key])} |")
    for heading, rows in [("Cada año: población primaria", summary["annual"]),("Cada año: subgrupo V4A high-expansion", summary["high_expansion"]["annual"])]:
        lines += ["", "## "+heading, "", "| Año | N OOS | N q90 | Spearman | Edge baseline | Edge q90 | Uplift | Dominancia q90 | Edge y uplift >0 |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in rows:
            lines.append(f"| {r['oos_year']} | {r['n_oos']} | {r['n_q90']} | {f(r['spearman'])} | {f(r['mean_target_baseline_atr'])} | {f(r['mean_target_q90_atr'])} | {f(r['uplift_q90_atr'])} | {f(100*r['dominance_q90'],4)}% | {'Sí' if r['edge_and_uplift_positive'] else 'No'} |")
    lines += ["", "Dentro de high-expansion se mantuvo el mismo q90 V7A del TRAIN completo. El baseline incluye todos los high-expansion elegibles del año. No se impusieron mínimos extra de muestra, magnitud o dominancia: los años con 27 y 58 seleccionados también se conservaron.", "", "## Macro-promedios descriptivos", "", f"- Media simple del edge q90 de los cinco años: **{f(macro['macro_mean_edge_q90_atr'])} ATR**.", f"- Media simple del uplift q90 de los cinco años: **{f(macro['macro_uplift_q90_atr'])} ATR**.", "- Peso exacto 1/5 por año; no son criterios adicionales ni sustituyen los pooled.", "", "## Top features: diagnóstico descriptivo", "", "Orden por promedio simple entre los cinco folds del gain normalizado de cada modelo. No mide causalidad ni acredita señal predictiva; no se usa para seleccionar variables o proponer otra etapa.", "", "| Posición | Feature | Gain normalizado medio |", "|---|---|---:|"]
    for row in ranking.head(10).itertuples(index=False):
        lines.append(f"| {row.rank} | {row.feature} | {f(row.mean_normalized_gain_percent,4)}% |")
    lines += ["", "## Ventanas y datos", "", "| Año OOS | N TRAIN | N OOS | Purga TRAIN | Purga OOS |", "|---|---:|---:|---:|---:|"]
    for row in audit["splits"]:
        lines.append(f"| {row['oos_year']} | {row['train_rows']} | {row['oos_rows']} | {row['purged_train_rows']} | {row['purged_oos_rows']} |")
    lines += ["", "El horizonte original termina 600 minutos desde el cierre H1 y puede contener cierres/gaps; se conservó esa política de V6A. Los eventos se solapan y no son operaciones independientes. El diagnóstico no incluye costes, spread, slippage, SL/TP ni rentabilidad ejecutable.", "", "## Artefactos conservados", "", f"Directorio completo: `{RUN}`.", "", "Contiene protocolo/config/código con snapshots y hashes, autorización y registro de reanudación, auditorías M1/eventos/linaje/sintéticas, matriz21features, targets separados, manifiesto de splits, cinco modelos y sus configuraciones, cinco CSV TRAIN, cinco CSV OOS, OOS conjunto, métricas por scope/año/deciles, gates, importancia de las21features, resumen, metadata y log. final_verification_v7a.json registra la verificación independiente y manifest_sha256.json cubre los artefactos finales.", "", "**Decisión final: REJECTED. Trabajo detenido tras este informe V7A; no se diseña ni ejecuta V7B.**", ""]
    report = "\n".join(lines)
    (RUN / "REPORT_V7A.md").write_text(report, encoding="utf-8")
    (BASE / "STATUS_V7A.md").write_text(report, encoding="utf-8")
    # Keep the original execution manifest before adding reporting artifacts.
    original_manifest = RUN / "execution_manifest_sha256.json"
    if not original_manifest.exists():
        original_manifest.write_bytes((RUN / "manifest_sha256.json").read_bytes())
    final_hashes = {str(p.relative_to(RUN)): sha(p) for p in sorted(RUN.rglob("*")) if p.is_file() and p.name != "manifest_sha256.json"}
    (RUN / "manifest_sha256.json").write_text(json.dumps({"run_id": summary["run_id"], "official_protocol_sha256": config["protocol_sha256"], "algorithm": "SHA256", "artifacts": final_hashes, "reporting_script_sha256": sha(Path(__file__)), "status_report_copy_sha256": sha(BASE / "STATUS_V7A.md")},indent=2),encoding="utf-8")
    print(json.dumps({"verification":"PASS", "verdict":summary["final_status"], "gates":gates, "artifacts":len(final_hashes), "report":str(RUN/'REPORT_V7A.md'), "status_report":str(BASE/'STATUS_V7A.md')},indent=2))


if __name__ == "__main__":
    main()
