
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. RUTAS Y PERIODO DE ESTUDIO
# ============================================================

base_dir = Path(__file__).resolve().parent

uva_path = base_dir / "2026UVA.xls"
uvb_path = base_dir / "2026UVB.xls"

fecha_inicio = "2026-04-13"
fecha_fin = "2026-05-10"

# Se utiliza el 11 de mayo como límite exclusivo
inicio = pd.Timestamp(fecha_inicio)
fin = pd.Timestamp(fecha_fin) + pd.Timedelta(days=1)

for p in (uva_path, uvb_path):
    if not p.exists():
        raise FileNotFoundError(f"No se encontró: {p}")


# ============================================================
# 2. CARGAR Y LIMPIAR LOS DATOS
# ============================================================

def cargar_radiacion(filepath, sheet_name):

    df = pd.read_excel(filepath, sheet_name=sheet_name)

    columnas_estaciones = [
        col for col in df.columns
        if col not in ["FECHA", "HORA"]
    ]

    datos = df[columnas_estaciones].apply(
        pd.to_numeric, errors="coerce"
    )

    # Eliminar valores inválidos
    datos = datos.where(datos > -90, np.nan)

    # Construir fecha y hora
    fecha = pd.to_datetime(df["FECHA"], errors="coerce")
    hora = pd.to_numeric(df["HORA"], errors="coerce")

    dt = fecha + pd.to_timedelta(hora - 1, unit="h")

    # Organizar los datos
    limpio = datos.copy()
    limpio["datetime"] = dt

    # Seleccionar el periodo de estudio
    limpio = limpio[
        (limpio["datetime"] >= inicio) &
        (limpio["datetime"] < fin)
    ].copy()

    # Promedio de las estaciones disponibles en cada instante
    limpio["promedio_estaciones"] = (
        limpio[columnas_estaciones].mean(axis=1)
    )

    # Número de estaciones válidas por instante
    limpio["estaciones_validas"] = (
        limpio[columnas_estaciones].count(axis=1)
    )

    return limpio


uva = cargar_radiacion(uva_path, "2026UVA")
uvb = cargar_radiacion(uvb_path, "2026UVB")


# ============================================================
# 3. CONSTRUIR LOS PERFILES HORARIOS
# ============================================================

def perfil_horario(df, nombre):

    datos = df.dropna(subset=["promedio_estaciones"]).copy()

    datos["hora"] = datos["datetime"].dt.hour

    perfil = datos.groupby("hora").agg(
        promedio=("promedio_estaciones", "mean"),
        maximo=("promedio_estaciones", "max"),
        registros=("promedio_estaciones", "count"),
        estaciones=("estaciones_validas", "mean"),
    )

    perfil = perfil.reindex(range(24))

    perfil = perfil.rename(columns={
        "promedio": f"{nombre}_prom",
        "maximo": f"{nombre}_max",
        "registros": f"{nombre}_registros",
        "estaciones": f"{nombre}_estaciones",
    })

    return perfil


uva_h = perfil_horario(uva, "uva")
uvb_h = perfil_horario(uvb, "uvb")


# ============================================================
# 4. COMBINAR UVA Y UVB
# ============================================================

perfil = pd.concat([uva_h, uvb_h], axis=1)

# Normalizar cada perfil respecto a su máximo horario.
# Así ambos contribuyen a la forma del perfil combinado,
# sin que sus distintas escalas numéricas dominen el resultado.

perfil["uva_norm"] = (
    perfil["uva_prom"] / perfil["uva_prom"].max()
)

perfil["uvb_norm"] = (
    perfil["uvb_prom"] / perfil["uvb_prom"].max()
)

# Perfil combinado relativo
perfil["UV_proxy"] = (
    perfil["uva_norm"] + perfil["uvb_norm"]
) / 2

# Normalización final: máximo igual a 1
perfil["UV_proxy"] = (
    perfil["UV_proxy"] / perfil["UV_proxy"].max()
)


# ============================================================
# 5. EXPORTAR LOS 24 VALORES HORARIOS
# ============================================================

perfil.index.name = "hora"

salida = base_dir / "perfil_radiacion_CDMX_2026.xlsx"

with pd.ExcelWriter(salida) as writer:

    perfil.to_excel(
        writer,
        sheet_name="Perfil_horario"
    )

    uva.to_excel(
        writer,
        sheet_name="Datos_UVA",
        index=False
    )

    uvb.to_excel(
        writer,
        sheet_name="Datos_UVB",
        index=False
    )


# También guardar el perfil en CSV
perfil.to_csv(
    base_dir / "perfil_radiacion_CDMX_2026.csv"
)


# ============================================================
# 6. MOSTRAR RESULTADOS
# ============================================================

print("\nPERFIL HORARIO DE RADIACIÓN")
print(f"Periodo: {fecha_inicio} al {fecha_fin}")

print(
    perfil[
        [
            "uva_prom",
            "uvb_prom",
            "uva_norm",
            "uvb_norm",
            "UV_proxy",
        ]
    ].round(4).to_string()
)

print("\nPERFIL RELATIVO PARA APROXIMAR k3t:")

print(
    np.array2string(
        perfil["UV_proxy"].to_numpy(),
        precision=4,
        separator=", "
    )
)

print(f"\nArchivo generado: {salida}")


# ============================================================
# 7. GRÁFICA DE LOS PERFILES
# ============================================================

horas = perfil.index

plt.figure(figsize=(11, 6))

plt.plot(
    horas,
    perfil["uva_norm"],
    marker="o",
    label="UVA normalizada"
)

plt.plot(
    horas,
    perfil["uvb_norm"],
    marker="o",
    label="UVB normalizada"
)

plt.plot(
    horas,
    perfil["UV_proxy"],
    marker="o",
    linewidth=2.5,
    label="Perfil combinado"
)

plt.xlabel("Hora del día")
plt.ylabel("Radiación relativa")
plt.title(
    "Perfil horario de radiación UVA y UVB\n"
    "CDMX, 13 de abril al 10 de mayo de 2026"
)

plt.xticks(range(24))
plt.ylim(bottom=0)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    base_dir / "perfil_radiacion_CDMX_2026.png",
    dpi=300
)

plt.show()
