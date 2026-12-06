V3 - ETAPA A: DIAGNOSTICO DE EDGE

Archivos que deben estar juntos:
- dataset_v2.csv
- config_v3.py
- trading_logic_v3.py
- prepare_dataset_v3.py
- run_diagnostics_v3.py

Paso 1:
python prepare_dataset_v3.py

Debe crear:
- dataset_v3.csv
- dataset_v3_audit.json

NO ejecutar run_diagnostics_v3.py hasta revisar dataset_v3_audit.json.

Paso 2, solo despues de aprobar la auditoria:
python run_diagnostics_v3.py

Debe crear una carpeta results_v3_diagnostics/diag_v3_... con:
- analysis_system_v3.log
- model_diagnostics_v3.csv
- walk_forward_diagnostics_v3.csv
- probability_bins_v3.csv
- regime_diagnostics_v3.csv
- selected_models_v3.json
- execution_metadata_v3.json

Esta etapa usa exclusivamente DEVELOPMENT 2016-2023.
No ejecuta VALIDATION 2024 ni TEST 2025-2026.

No existe run_backtest_v3.py todavia de forma intencional.
Primero hay que comprobar que LONG y/o SHORT tienen capacidad predictiva OOS real.
