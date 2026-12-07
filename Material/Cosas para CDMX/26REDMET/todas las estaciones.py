
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import unicodedata
import numpy as np

# ==========================================
# 1. CONFIGURACION
# ==========================================

CARPETA = Path(__file__).parent

ARCHIVOS = {
    "RH": "2026RH.xls",
    "TMP": "2026TMP.xls",
    "WDR": "2026WDR.xls",
    "WSP": "2026WSP.xls"
}

FECHA_INICIO = pd.Timestamp("2026-04-13")
FECHA_FIN = pd.Timestamp("2026-05-10")

# ==========================================
# 2. FUNCIONES AUXILIARES
# ==========================================

def normalizar(texto):
    texto = str(texto).strip().upper()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        c for c in texto
        if not unicodedata.combining(c)
    )
    return texto


def buscar_columna(columnas, opciones):

    columnas_normalizadas = {
        normalizar(col): col for col in columnas
    }

    for opcion in opciones:
        clave = normalizar(opcion)

        if clave in columnas_normalizadas:
            return columnas_normalizadas[clave]

    raise ValueError(
        f"No se encontró ninguna columna de {opciones}.\n"
        f"Columnas disponibles: {list(columnas)}"
    )


def limpiar_archivo(ruta, variable):

    print(f"\nProcesando {ruta.name}...")

    # Leer Excel
    df = pd.read_excel(ruta)

    # Identificar columnas
    col_fecha = buscar_columna(
        df.columns, ["FECHA", "DATE"]
    )

    col_hora = buscar_columna(
        df.columns, ["HORA", "HOUR"]
    )

    # Identificar todas las estaciones
    columnas_estaciones = [
        col for col in df.columns
        if col not in [col_fecha, col_hora]
    ]

    # Extraer fecha, hora y todas las estaciones
    datos = df[
        [col_fecha, col_hora] + columnas_estaciones
    ].copy()

    datos.columns = (
        ["Fecha", "Hora"] +
        [str(col) for col in columnas_estaciones]
    )

    # Convertir fecha
    datos["Fecha"] = pd.to_datetime(
        datos["Fecha"],
        errors="coerce"
    )

    # Convertir hora
    datos["Hora"] = pd.to_numeric(
        datos["Hora"],
        errors="coerce"
    )

    # Limpiar valores faltantes y convertir a numéricos
    for estacion in columnas_estaciones:

        estacion = str(estacion)

        datos[estacion] = datos[estacion].replace(
            ["nr", "NR", "N/R", "-", "", "NA"],
            pd.NA
        )

        datos[estacion] = pd.to_numeric(
            datos[estacion],
            errors="coerce"
        )

        datos[estacion] = datos[estacion].where(
            datos[estacion] > -90,
            np.nan
        )

    # Eliminar fechas u horas inválidas
    datos = datos.dropna(
        subset=["Fecha", "Hora"]
    )

    # Filtrar fechas
    datos = datos[
        (datos["Fecha"].dt.normalize() >= FECHA_INICIO) &
        (datos["Fecha"].dt.normalize() <= FECHA_FIN)
    ]

    # Conservar horas de 1 a 24
    datos = datos[
        datos["Hora"].between(1, 24)
    ]

    # Revisar duplicados
    duplicados = datos.duplicated(
        subset=["Fecha", "Hora"]
    ).sum()

    if duplicados > 0:
        print(f"  Advertencia: {duplicados} duplicados.")
        datos = datos.drop_duplicates(
            subset=["Fecha", "Hora"],
            keep="first"
        )

    # Calcular promedio de todas las estaciones por registro
    datos[variable] = datos[
        [str(col) for col in columnas_estaciones]
    ].mean(axis=1)

    # Conservar fecha, hora y promedio general
    datos = datos[
        ["Fecha", "Hora", variable]
    ]

    # Ordenar
    datos = datos.sort_values(
        ["Fecha", "Hora"]
    ).reset_index(drop=True)

    print(f"  Estaciones consideradas: {len(columnas_estaciones)}")
    print(f"  Registros: {len(datos)}")
    print(
        f"  Valores faltantes: "
        f"{datos[variable].isna().sum()}"
    )

    return datos


# ==========================================
# 3. PROCESAR VARIABLES
# ==========================================

resultados = {}

for variable, nombre_archivo in ARCHIVOS.items():

    ruta = CARPETA / nombre_archivo

    if not ruta.exists():
        print(f"ERROR: No se encontró {nombre_archivo}")
        continue

    resultados[variable] = limpiar_archivo(
        ruta, variable
    )

if not resultados:
    raise RuntimeError("No se pudo procesar ningún archivo.")


# ==========================================
# 4. UNIR LAS VARIABLES
# ==========================================

datos_finales = None

for variable, datos in resultados.items():

    if datos_finales is None:
        datos_finales = datos
    else:
        datos_finales = datos_finales.merge(
            datos,
            on=["Fecha", "Hora"],
            how="outer"
        )

datos_finales = datos_finales.sort_values(
    ["Fecha", "Hora"]
).reset_index(drop=True)


# ==========================================
# 5. GUARDAR DATOS LIMPIOS
# ==========================================

salida = CARPETA / "REDMET_PED_2026_limpio.xlsx"

with pd.ExcelWriter(
    salida,
    engine="openpyxl"
) as writer:

    datos_finales.to_excel(
        writer,
        sheet_name="Datos_PED",
        index=False
    )

    for variable, datos in resultados.items():
        datos.to_excel(
            writer,
            sheet_name=variable,
            index=False
        )

print("\nDatos limpios guardados:", salida)


# ==========================================
# 6. CONSTRUIR PERFILES HORARIOS
# ==========================================

datos_perfiles = datos_finales.copy()

# Convertir horas RAMA/REDMET de 1-24 a 0-23
datos_perfiles["Hora_dia"] = (
    datos_perfiles["Hora"] - 1
)

variables = ["RH", "TMP", "WDR", "WSP"]

# Calcular promedio y número de observaciones
perfiles = (
    datos_perfiles
    .groupby("Hora_dia")[variables]
    .agg(["mean", "count"])
)

# Asegurar las 24 horas
perfiles = perfiles.reindex(range(24))

promedios = perfiles.xs(
    "mean", axis=1, level=1
)

conteos = perfiles.xs(
    "count", axis=1, level=1
)

promedios.index.name = "Hora"
conteos.index.name = "Hora"

print("\nPromedios horarios:")
print(promedios.round(2))

print("\nObservaciones por hora:")
print(conteos)


# ==========================================
# 7. GENERAR GRAFICAS
# ==========================================

CARPETA_GRAFICAS = CARPETA / "graficas_REDMET"

CARPETA_GRAFICAS.mkdir(exist_ok=True)

nombres = {
    "RH": "Humedad relativa",
    "TMP": "Temperatura",
    "WDR": "Direccion del viento",
    "WSP": "Velocidad del viento"
}

unidades = {
    "RH": "%",
    "TMP": "°C",
    "WDR": "grados",
    "WSP": "m/s"
}

for variable in variables:

    plt.figure(figsize=(10, 5))

    plt.plot(
        promedios.index,
        promedios[variable],
        marker="o",
        linewidth=2
    )

    plt.xticks(range(24))
    plt.xlabel("Hora del día")
    plt.ylabel(
        f"{nombres[variable]} ({unidades[variable]})"
    )

    plt.title(
        f"Perfil horario de {nombres[variable]} - "
        "Promedio de todas las estaciones"
    )

    plt.grid(True, alpha=0.3)
    plt.xlim(0, 23)
    plt.tight_layout()

    ruta_grafica = (
        CARPETA_GRAFICAS /
        f"perfil_horario_{variable}.png"
    )

    plt.savefig(ruta_grafica, dpi=300)
    plt.show()
    plt.close()


# ==========================================
# 8. GUARDAR PERFILES EN EXCEL
# ==========================================

salida_perfiles = (
    CARPETA / "Perfiles_horarios_PED.xlsx"
)

with pd.ExcelWriter(
    salida_perfiles,
    engine="openpyxl"
) as writer:

    promedios.to_excel(
        writer,
        sheet_name="Promedios"
    )

    conteos.to_excel(
        writer,
        sheet_name="Observaciones"
    )

print("\n================================")
print("PROCESAMIENTO REDMET TERMINADO")
print("================================")

print(f"Datos limpios: {salida}")
print(f"Perfiles horarios: {salida_perfiles}")
print(f"Graficas: {CARPETA_GRAFICAS}")


###########################################################
# PROMEDIO DE TEMPERATURA
###########################################################

filepath = Path(__file__).parent / "2026TMP.xls"

fecha_inicio = pd.Timestamp("2026-04-13")
fecha_fin = pd.Timestamp("2026-05-10")

df = pd.read_excel(
    filepath,
    sheet_name="2026TMP"
)

df["Fecha"] = pd.to_datetime(
    df["FECHA"],
    errors="coerce"
)

df["Hora"] = pd.to_numeric(
    df["HORA"],
    errors="coerce"
)

# Identificar todas las estaciones
columnas_estaciones = [
    col for col in df.columns
    if normalizar(col) not in ["FECHA", "HORA"]
]

# Convertir valores de todas las estaciones
tmp_estaciones = df[columnas_estaciones].apply(
    pd.to_numeric,
    errors="coerce"
).where(
    lambda x: x > -90,
    np.nan
)

# Calcular promedio de todas las estaciones por registro
tmp = tmp_estaciones.mean(axis=1)

mask = (
    (df["Fecha"].dt.normalize() >= fecha_inicio)
    & (df["Fecha"].dt.normalize() <= fecha_fin)
    & (df["Hora"].between(1, 24))
)

tmp_periodo = tmp.loc[mask].dropna()

prom_diario = (
    pd.DataFrame({
        "Dia": df.loc[mask, "Fecha"].dt.normalize(),
        "TMP": tmp.loc[mask]
    })
    .groupby("Dia")["TMP"]
    .mean()
)

print(
    f"Promedio general de temperatura "
    f"({fecha_inicio.date()} a {fecha_fin.date()}): "
    f"{tmp_periodo.mean():.2f} °C"
)

print("\nPromedio diario:")
print(prom_diario.round(2).to_string())
