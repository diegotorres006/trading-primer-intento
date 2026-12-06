# Ejecución del test mensual V8A

1. En cTrader Automate, cree un cBot y pegue/compile `V8ATickMonthExporter.cs`.
2. Adjunte el cBot al símbolo exacto `EURUSD` (no un sufijo distinto) en una cuenta Pepperstone-cTrader con acceso al histórico deseado.
3. Fije `TargetYear=2023`, `TargetMonth=12` (un único mes DEVELOPMENT), `OutputRoot=C:\cTraderLogs\v8A\tick_data` y deje `MaxHistoryLoadCalls=10000` salvo diagnóstico.
4. Ejecútelo una vez. No cambie el año a 2024 o posterior: los parámetros y el guard duro lo rechazan. El CSV se crea solo tras completar el mes; un fallo deja `.partial` o ningún CSV.
5. Ejecute, desde PowerShell: `python C:\cTraderLogs\v8A\audit_tick_csv_v8a.py C:\cTraderLogs\v8A\tick_data\EURUSD\year=2023\month=12\EURUSD_ticks_2023_12.csv`.

El `.audit.json` del cBot contiene carga/escritura, timestamps, repetidos, orden, secuencia, Bid/Ask, gap, precisión efectiva (mínimo incremento), límite 2024+, SHA256, RAM aproximada y bytes. La auditoría Python añade duplicados exactos globales mediante SQLite de disco, sin retener el CSV en RAM.

Limitación de API: `Ticks.LoadMoreHistory()` agrega historia al inicio de una colección que conserva lo cargado; cTrader no documenta una API de rango ni descarga de páginas ya cargadas. Por ello el cBot transmite el CSV y no carga el CSV completo, pero la memoria de la propia colección `Ticks` puede crecer al retroceder. La prueba mensual debe vigilar `peak_working_set_bytes_approx`; no autoriza una exportación completa.
