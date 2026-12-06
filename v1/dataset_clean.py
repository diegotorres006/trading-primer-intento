import pandas as pd
import numpy as np
import sys
import os

def clean_dataset(input_file="v1/EURUSD_Data.csv", output_file="dataset_clean-200.csv", report_file="dataset_report-200.txt"):
    try:
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"El archivo {input_file} no existe.")

        df = pd.read_csv(input_file)
        
        if df.empty:
            raise ValueError("El archivo CSV esta vacio.")

        required_columns = ['open', 'high', 'low', 'close', 'tick_volume', 'timestamp_utc']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise KeyError(f"Faltan las siguientes columnas obligatorias: {missing_columns}")

        original_rows = len(df)

        try:
            df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
        except Exception as e:
            raise ValueError(f"Error al convertir timestamp_utc a datetime: {str(e)}")

        df = df.sort_values('timestamp_utc').reset_index(drop=True)

        invalid_ohlc_mask = (df['high'] < df['low']) | (df['high'] < df['open']) | \
                            (df['high'] < df['close']) | (df['low'] > df['open']) | \
                            (df['low'] > df['close'])
        invalid_ohlc = int(invalid_ohlc_mask.sum())

        for col in df.columns:
            if col not in ['symbol', 'timeframe', 'timestamp_utc']:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        pip_size = df['pip_size'] if 'pip_size' in df.columns else 0.0001

        for w in [5, 10, 20, 50, 100, 200]:
            df[f'sma_{w}'] = df['close'].rolling(window=w).mean()

        for w in [5, 10, 20, 50, 100, 200]:
            df[f'ema_{w}'] = df['close'].ewm(span=w, min_periods=w, adjust=False).mean()

        delta = df['close'].diff()
        gain = delta.clip(lower=0)
        loss = -1 * delta.clip(upper=0)
        for w in [7, 14, 21]:
            avg_gain = gain.ewm(alpha=1/w, min_periods=w, adjust=False).mean()
            avg_loss = loss.ewm(alpha=1/w, min_periods=w, adjust=False).mean()
            rs = avg_gain / avg_loss
            rsi_vals = 100 - (100 / (1 + rs))
            df[f'rsi_{w}'] = rsi_vals.where(avg_loss != 0, 100)

        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - df['close'].shift(1)).abs()
        tr3 = (df['low'] - df['close'].shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        for w in [7, 14, 21]:
            df[f'atr_{w}'] = tr.ewm(alpha=1/w, min_periods=w, adjust=False).mean()

        df['atr_14_pips'] = df['atr_14'] / pip_size

        ema_12 = df['close'].ewm(span=12, min_periods=12, adjust=False).mean()
        ema_26 = df['close'].ewm(span=26, min_periods=26, adjust=False).mean()
        df['macd'] = ema_12 - ema_26
        df['macd_signal'] = df['macd'].ewm(span=9, min_periods=9, adjust=False).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']

        for w in [5, 10, 20, 50]:
            df[f'volume_sma_{w}'] = df['tick_volume'].rolling(window=w).mean()
        for w in [5, 20]:
            df[f'volume_ratio_{w}'] = df['tick_volume'] / df[f'volume_sma_{w}']

        for w in [5, 10, 20, 50, 100]:
            df[f'rolling_high_{w}'] = df['high'].rolling(window=w).max()
            df[f'rolling_low_{w}'] = df['low'].rolling(window=w).min()

        for w in [10, 20, 50]:
            df[f'rolling_std_{w}'] = df['close'].rolling(window=w).std()

        for w in [20, 50, 100, 200]:
            df[f'close_vs_ema{w}'] = (df['close'] - df[f'ema_{w}']) / pip_size
            df[f'above_ema{w}'] = (df['close'] > df[f'ema_{w}']).astype(float)
            df.loc[df[f'ema_{w}'].isna(), f'above_ema{w}'] = np.nan

        df['ema20_vs_ema50'] = (df['ema_20'] - df['ema_50']) / pip_size
        df['ema50_vs_ema100'] = (df['ema_50'] - df['ema_100']) / pip_size
        df['ema100_vs_ema200'] = (df['ema_100'] - df['ema_200']) / pip_size

        for w in [5, 10, 20, 50]:
            df[f'distance_to_high_{w}'] = (df[f'rolling_high_{w}'] - df['close']) / pip_size
            df[f'distance_to_low_{w}'] = (df['close'] - df[f'rolling_low_{w}']) / pip_size
            
            df[f'breakout_high_{w}'] = (df['high'] > df[f'rolling_high_{w}'].shift(1)).astype(float)
            df.loc[df[f'rolling_high_{w}'].shift(1).isna(), f'breakout_high_{w}'] = np.nan
            
            df[f'breakout_low_{w}'] = (df['low'] < df[f'rolling_low_{w}'].shift(1)).astype(float)
            df.loc[df[f'rolling_low_{w}'].shift(1).isna(), f'breakout_low_{w}'] = np.nan

        for w in [10, 20, 50, 100]:
            range_diff = df[f'rolling_high_{w}'] - df[f'rolling_low_{w}']
            df[f'position_in_range_{w}'] = (df['close'] - df[f'rolling_low_{w}']) / range_diff

        for w in [1, 2, 3, 5, 10, 20]:
            df[f'return_{w}'] = (df['close'] - df['close'].shift(w)) / df['close'].shift(w)
        for w in [1, 5, 10, 20]:
            df[f'return_{w}_pct'] = df[f'return_{w}'] * 100

        if len(df) <= 200:
            raise ValueError("El dataset tiene 200 filas o menos. No se puede eliminar el historial requerido.")

        df = df.iloc[200:].reset_index(drop=True)
        if 'row_index' in df.columns:
            df['row_index'] = range(len(df))

        numeric_df = df.select_dtypes(include=[np.number])
        inf_counts = np.isinf(numeric_df).sum()
        total_infs = int(inf_counts.sum())
        
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        nan_counts = df.isna().sum()
        
        dup_rows = int(df.duplicated().sum())
        dup_timestamps = int(df.duplicated(subset=['timestamp_utc']).sum())

        try:
            df.to_csv(output_file, index=False)
        except Exception as e:
            raise IOError(f"Error al escribir el archivo de salida {output_file}: {str(e)}")

        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write("REPORTE DE LIMPIEZA DE DATASET\n")
                f.write("="*30 + "\n\n")
                f.write(f"Filas originales: {original_rows}\n")
                f.write(f"Filas eliminadas (historial 200 velas): 200\n")
                f.write(f"Filas finales: {len(df)}\n")
                f.write(f"Columnas: {len(df.columns)}\n")
                f.write(f"Nuevo rango temporal: {df['timestamp_utc'].min()} a {df['timestamp_utc'].max()}\n")
                f.write(f"Filas duplicadas: {dup_rows}\n")
                f.write(f"Timestamps duplicados: {dup_timestamps}\n")
                f.write(f"Velas con OHLC invalido: {invalid_ohlc}\n")
                f.write(f"Valores infinitos totales detectados y convertidos a NaN: {total_infs}\n\n")
                f.write("CONFIRMACION DE INTEGRIDAD:\n")
                f.write("- Todas las features utilizan solo informacion historica.\n")
                f.write("- Las primeras 200 filas se eliminaron despues del calculo de features.\n")
                f.write("- Los targets futuros no se utilizaron para calcular ninguna feature.\n\n")
                f.write("CANTIDAD DE NaN POR COLUMNA:\n")
                for col, count in nan_counts.items():
                    if count > 0:
                        f.write(f"{col}: {count}\n")
                f.write("\nTIPOS DE DATOS:\n")
                for col, dtype in df.dtypes.items():
                    f.write(f"{col}: {dtype}\n")
        except Exception as e:
            raise IOError(f"Error al escribir el reporte {report_file}: {str(e)}")

        print(f"Limpieza finalizada. Archivos generados: {output_file}, {report_file}")

    except Exception as e:
        print(f"Error fatal durante la ejecucion: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        clean_dataset(input_file=sys.argv[1])
    else:
        clean_dataset(input_file="v1/EURUSD_Data.csv")