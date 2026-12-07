from pathlib import Path
import numpy as np
import pandas as pd

# 1. Resolver rutas relativas a la ubicación del script
base_dir = Path(__file__).resolve().parent
uva_path = base_dir / "2026UVA.xls"
uvb_path = base_dir / "2026UVB.xls"

for p in (uva_path, uvb_path):
  if not p.exists():
    raise FileNotFoundError(
        f"No se encontró '{p}'. Archivos en {base_dir}: {list(base_dir.glob('*.xls*'))}"
    )


def cargar_estacion_semanal(filepath: Path, sheet_name: str, col: str = "PED"):
  df = pd.read_excel(filepath, sheet_name=sheet_name)
  valores = pd.to_numeric(df[col], errors="coerce")
  valores = valores.where(valores > -90, np.nan)

  dt = pd.to_datetime(df["FECHA"]) + pd.to_timedelta(df["HORA"] - 1, unit="h")
  limpio = pd.DataFrame({"datetime": dt, "valor": valores}).sort_values(
      "datetime"
  )
  limpio["semana"] = limpio["datetime"].dt.to_period("W-SUN")  # Lunes a domingo

  return (
      limpio.groupby("semana", as_index=False)
      .agg(
          inicio=("datetime", "min"),
          fin=("datetime", "max"),
          promedio=("valor", "mean"),
          maximo=("valor", "max"),
          horas_validas=("valor", "count"),
      )
      .sort_values("inicio")
      .reset_index(drop=True)
  )


# 2. Cargar y resumir semanalmente UVA y UVB en PED
uva_sem = cargar_estacion_semanal(uva_path, "2026UVA", "PED").rename(
    columns={
        "promedio": "uva_prom",
        "maximo": "uva_max",
        "horas_validas": "uva_hrs",
    }
)
uvb_sem = cargar_estacion_semanal(uvb_path, "2026UVB", "PED").rename(
    columns={
        "promedio": "uvb_prom",
        "maximo": "uvb_max",
        "horas_validas": "uvb_hrs",
    }
)

semanal = (
    pd.merge(
        uva_sem[["semana", "inicio", "fin", "uva_prom", "uva_max", "uva_hrs"]],
        uvb_sem[["semana", "uvb_prom", "uvb_max", "uvb_hrs"]],
        on="semana",
    )
    .sort_values("inicio")
    .reset_index(drop=True)
)

# 3. Estandarizar (Z-score) y calcular I_UV = (Z_UVA + Z_UVB) / 2
semanal["z_uva"] = (semanal["uva_prom"] - semanal["uva_prom"].mean()) / semanal[
    "uva_prom"
].std(ddof=1)
semanal["z_uvb"] = (semanal["uvb_prom"] - semanal["uvb_prom"].mean()) / semanal[
    "uvb_prom"
].std(ddof=1)
semanal["i_uv"] = 0.5 * (semanal["z_uva"] + semanal["z_uvb"])

# 4. Evaluar ventanas móviles de 4 semanas consecutivas
semanal["i_uv_4sem"] = semanal["i_uv"].rolling(window=4).mean()
semanal["uva_4sem"] = semanal["uva_prom"].rolling(window=4).mean()
semanal["uvb_4sem"] = semanal["uvb_prom"].rolling(window=4).mean()
semanal["inicio_4sem"] = semanal["inicio"].shift(3)

mejor_idx = semanal["i_uv_4sem"].idxmax()
mejor = semanal.loc[mejor_idx]

print(
    "4 semanas consecutivas con mayor radiación solar combinada (PED):\n"
    f"Del {mejor['inicio_4sem'].strftime('%Y-%m-%d')} al {mejor['fin'].strftime('%Y-%m-%d')}\n"
    f"I_UV promedio: {mejor['i_uv_4sem']:.3f} | UVA prom.: {mejor['uva_4sem']:.3f} | UVB prom.: {mejor['uvb_4sem']:.3f}\n"
)

print("Ranking de las 5 mejores ventanas de 4 semanas consecutivas:")
top5 = semanal.dropna(subset=["i_uv_4sem"]).sort_values(
    "i_uv_4sem", ascending=False
)[["inicio_4sem", "fin", "i_uv_4sem", "uva_4sem", "uvb_4sem"]].head(5)
print(top5.to_string(index=False))

print("\nDesglose semanal de la ventana ganadora:")
print(
    semanal.loc[
        mejor_idx - 3 : mejor_idx,
        ["inicio", "fin", "uva_prom", "uvb_prom", "z_uva", "z_uvb", "i_uv"],
    ].to_string(index=False)
)