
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
            f"No se encontró '{p}'. Archivos en {base_dir}: "
            f"{list(base_dir.glob('*.xls*'))}"
        )


def cargar_estacion_semanal(filepath: Path, sheet_name: str):
    df = pd.read_excel(filepath, sheet_name=sheet_name)

    # Identificar todas las columnas correspondientes a estaciones
    columnas_estaciones = [
        col for col in df.columns if col not in ["FECHA", "HORA"]
    ]

    # Convertir los registros a valores numéricos
    datos = df[columnas_estaciones].apply(
        pd.to_numeric, errors="coerce"
    )

    # Eliminar valores inválidos
    datos = datos.where(datos > -90, np.nan)

    # Construir fecha y hora
    fecha = pd.to_datetime(df["FECHA"])
    hora = pd.to_numeric(df["HORA"], errors="coerce")

    dt = fecha + pd.to_timedelta(hora - 1, unit="h")

    # Asociar cada registro con su semana
    limpio = datos.copy()
    limpio["datetime"] = dt
    limpio["semana"] = limpio["datetime"].dt.to_period("W-SUN")

    # 2. Calcular primero los promedios semanales de cada estación
    promedios_estacion = (
        limpio.groupby("semana")[columnas_estaciones].mean()
    )

    # Calcular máximos semanales de cada estación
    maximos_estacion = (
        limpio.groupby("semana")[columnas_estaciones].max()
    )

    # Contabilizar registros válidos por estación
    horas_estacion = (
        limpio.groupby("semana")[columnas_estaciones].count()
    )

    # 3. Obtener el promedio general de todas las estaciones
    semanal = pd.DataFrame({
        "promedio": promedios_estacion.mean(axis=1),
        "maximo": maximos_estacion.max(axis=1),
        "horas_validas": horas_estacion.sum(axis=1),
        "estaciones_validas": promedios_estacion.notna().sum(axis=1),
    })

    # Recuperar fechas de inicio y fin de cada semana
    fechas = (
        limpio.groupby("semana")["datetime"]
        .agg(inicio="min", fin="max")
    )

    semanal = semanal.join(fechas)

    return semanal.reset_index().sort_values("inicio").reset_index(drop=True)


# 4. Cargar y resumir semanalmente TODAS las estaciones de UVA y UVB
uva_sem = cargar_estacion_semanal(
    uva_path, "2026UVA"
).rename(columns={
    "promedio": "uva_prom",
    "maximo": "uva_max",
    "horas_validas": "uva_hrs",
    "estaciones_validas": "uva_estaciones",
})

uvb_sem = cargar_estacion_semanal(
    uvb_path, "2026UVB"
).rename(columns={
    "promedio": "uvb_prom",
    "maximo": "uvb_max",
    "horas_validas": "uvb_hrs",
    "estaciones_validas": "uvb_estaciones",
})


# 5. Combinar UVA y UVB por semana
semanal = (
    pd.merge(
        uva_sem[
            ["semana", "inicio", "fin", "uva_prom", "uva_max",
             "uva_hrs", "uva_estaciones"]
        ],
        uvb_sem[
            ["semana", "uvb_prom", "uvb_max",
             "uvb_hrs", "uvb_estaciones"]
        ],
        on="semana",
        how="outer",
    )
    .sort_values("inicio")
    .reset_index(drop=True)
)


# 6. Estandarizar (Z-score) y calcular I_UV
semanal["z_uva"] = (
    semanal["uva_prom"] - semanal["uva_prom"].mean()
) / semanal["uva_prom"].std(ddof=1)

semanal["z_uvb"] = (
    semanal["uvb_prom"] - semanal["uvb_prom"].mean()
) / semanal["uvb_prom"].std(ddof=1)

semanal["i_uv"] = 0.5 * (
    semanal["z_uva"] + semanal["z_uvb"]
)


# 7. Evaluar ventanas móviles de 4 semanas consecutivas
semanal["i_uv_4sem"] = semanal["i_uv"].rolling(
    window=4, min_periods=4
).mean()

semanal["uva_4sem"] = semanal["uva_prom"].rolling(
    window=4, min_periods=4
).mean()

semanal["uvb_4sem"] = semanal["uvb_prom"].rolling(
    window=4, min_periods=4
).mean()

semanal["inicio_4sem"] = semanal["inicio"].shift(3)


# 8. Identificar la ventana con mayor radiación combinada
if semanal["i_uv_4sem"].notna().sum() == 0:
    raise ValueError(
        "No existen cuatro semanas consecutivas con datos válidos "
        "tanto de UVA como de UVB."
    )

mejor_idx = semanal["i_uv_4sem"].idxmax()
mejor = semanal.loc[mejor_idx]

print(
    "4 semanas consecutivas con mayor radiación solar combinada "
    "(PROMEDIO DE TODAS LAS ESTACIONES):\n"
    f"Del {mejor['inicio_4sem'].strftime('%Y-%m-%d')} "
    f"al {mejor['fin'].strftime('%Y-%m-%d')}\n"
    f"I_UV promedio: {mejor['i_uv_4sem']:.3f} | "
    f"UVA prom.: {mejor['uva_4sem']:.3f} | "
    f"UVB prom.: {mejor['uvb_4sem']:.3f}\n"
)

# 9. Ranking de las 5 mejores ventanas
print("Ranking de las 5 mejores ventanas de 4 semanas consecutivas:")

top5 = (
    semanal.dropna(subset=["i_uv_4sem"])
    .sort_values("i_uv_4sem", ascending=False)
    [["inicio_4sem", "fin", "i_uv_4sem", "uva_4sem", "uvb_4sem"]]
    .head(5)
)

print(top5.to_string(index=False))


# 10. Desglose semanal de la ventana ganadora
print("\nDesglose semanal de la ventana ganadora:")

print(
    semanal.loc[
        mejor_idx - 3:mejor_idx,
        [
            "inicio", "fin",
            "uva_prom", "uvb_prom",
            "z_uva", "z_uvb", "i_uv",
            "uva_estaciones", "uvb_estaciones",
        ],
    ].to_string(index=False)
)
