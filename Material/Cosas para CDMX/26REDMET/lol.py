from pathlib import Path
import numpy as np
import pandas as pd

# 1. Resolver la ruta relativa a la carpeta donde está este script (.py)
base_dir = Path(__file__).resolve().parent
filepath = base_dir / "2026TMP.xls"

# Si el archivo está en otra carpeta cercana, por ejemplo en la carpeta padre:
# filepath = base_dir.parent / "2026TMP.xls"

if not filepath.exists():
    archivos_cercanos = list(base_dir.glob("*.xls*"))
    raise FileNotFoundError(
        f"No se encontró '{filepath}'. Archivos Excel en {base_dir}: {archivos_cercanos}"
    )

# 2. Cargar la base de datos
df = pd.read_excel(filepath, sheet_name="2026TMP")

# 3. Limpiar valores inválidos/faltantes (-99) en la estación PED
df["PED_temp"] = pd.to_numeric(df["PED"], errors="coerce")
df.loc[df["PED_temp"] <= -90, "PED_temp"] = np.nan

# 4. Construir marca de tiempo (HORA va de 1 a 24 -> restamos 1 hora)
df["datetime"] = pd.to_datetime(df["FECHA"]) + pd.to_timedelta(
    df["HORA"] - 1, unit="h"
)
df = df.sort_values("datetime").reset_index(drop=True)

# 5. Agrupar por semana calendario (lunes a domingo)
df["semana"] = df["datetime"].dt.to_period("W-SUN")

semanal = (
    df.groupby("semana", as_index=False)
    .agg(
        inicio=("datetime", "min"),
        fin=("datetime", "max"),
        temp_promedio=("PED_temp", "mean"),
        temp_maxima=("PED_temp", "max"),
        horas_validas=("PED_temp", "count"),
    )
    .sort_values("inicio")
    .reset_index(drop=True)
)

# 6. Calcular el promedio móvil de 4 semanas consecutivas
semanal["prom_4_semanas"] = semanal["temp_promedio"].rolling(window=4).mean()
semanal["inicio_4_sem"] = semanal["inicio"].shift(3)

mejor_idx = semanal["prom_4_semanas"].idxmax()
mejor_4_sem = semanal.loc[mejor_idx]

print(
    f"4 semanas consecutivas más calurosas: "
    f"{mejor_4_sem['inicio_4_sem'].strftime('%Y-%m-%d')} al "
    f"{mejor_4_sem['fin'].strftime('%Y-%m-%d')} "
    f"| Promedio: {mejor_4_sem['prom_4_semanas']:.2f} °C\n"
)

print("Desglose de esas 4 semanas:")
print(
    semanal.loc[
        mejor_idx - 3 : mejor_idx,
        ["inicio", "fin", "temp_promedio", "temp_maxima", "horas_validas"],
    ].to_string(index=False)
)