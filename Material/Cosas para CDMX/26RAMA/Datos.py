
import pandas as pd
from pathlib import Path
import unicodedata

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

CARPETA = Path(__file__).parent

ARCHIVOS = {
    "NO": "2026NO.xls",
    "NO2": "2026NO2.xls",
    "NOX": "2026NOX.xls",
    "O3": "2026O3.xls"
}

ESTACION = "CCA"

FECHA_INICIO = pd.Timestamp("2026-04-13")
FECHA_FIN = pd.Timestamp("2026-05-10")

# ==========================================
# 2. FUNCIONES AUXILIARES
# ==========================================

def normalizar(texto):
    """Normaliza nombres de columnas."""
    texto = str(texto).strip().upper()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        c for c in texto if not unicodedata.combining(c)
    )
    return texto


def buscar_columna(columnas, opciones):
    """Encuentra una columna aunque tenga variaciones de escritura."""
    columnas_normalizadas = {
        normalizar(col): col for col in columnas
    }

    for opcion in opciones:
        clave = normalizar(opcion)
        if clave in columnas_normalizadas:
            return columnas_normalizadas[clave]

    raise ValueError(
        f"No se encontró ninguna de estas columnas: {opciones}\n"
        f"Columnas disponibles: {list(columnas)}"
    )


def limpiar_archivo(ruta, contaminante):
    """Lee, filtra y limpia un archivo RAMA."""

    print(f"\nProcesando {ruta.name}...")

    # Leer la primera hoja del Excel
    df = pd.read_excel(ruta)

    # Identificar columnas
    col_fecha = buscar_columna(
        df.columns, ["FECHA", "DATE"]
    )

    col_hora = buscar_columna(
        df.columns, ["HORA", "HOUR"]
    )

    col_cca = buscar_columna(
        df.columns, [ESTACION]
    )

    # Extraer únicamente fecha, hora y estación CCA
    datos = df[[col_fecha, col_hora, col_cca]].copy()

    datos.columns = ["Fecha", "Hora", contaminante]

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

    # Limpiar valores faltantes
    datos[contaminante] = (
        datos[contaminante]
        .replace(["nr", "NR", "N/R", "-", ""], pd.NA)
    )

    datos[contaminante] = pd.to_numeric(
        datos[contaminante],
        errors="coerce"
    )

    # Eliminar filas sin fecha u hora válida
    datos = datos.dropna(subset=["Fecha", "Hora"])

    # Filtrar periodo de estudio
    datos = datos[
        (datos["Fecha"].dt.normalize() >= FECHA_INICIO) &
        (datos["Fecha"].dt.normalize() <= FECHA_FIN)
    ]

    # Conservar horas de 1 a 24
    datos = datos[
        datos["Hora"].between(1, 24)
    ]

    # Eliminar registros duplicados
    duplicados = datos.duplicated(
        subset=["Fecha", "Hora"]
    ).sum()

    if duplicados > 0:
        print(f"  Advertencia: {duplicados} registros duplicados.")

        datos = datos.drop_duplicates(
            subset=["Fecha", "Hora"],
            keep="first"
        )

    # Ordenar cronológicamente
    datos = datos.sort_values(
        ["Fecha", "Hora"]
    ).reset_index(drop=True)

    print(f"  Registros obtenidos: {len(datos)}")
    print(f"  Valores faltantes: {datos[contaminante].isna().sum()}")

    return datos


# ==========================================
# 3. PROCESAR LOS CUATRO CONTAMINANTES
# ==========================================

resultados = {}

for contaminante, nombre_archivo in ARCHIVOS.items():

    ruta = CARPETA / nombre_archivo

    if not ruta.exists():
        print(f"ERROR: No se encontró {nombre_archivo}")
        continue

    resultados[contaminante] = limpiar_archivo(
        ruta, contaminante
    )


# ==========================================
# 4. UNIR LOS CONTAMINANTES
# ==========================================

if len(resultados) == 0:
    raise RuntimeError("No se pudo procesar ningún archivo.")

datos_finales = None

for contaminante, datos in resultados.items():

    if datos_finales is None:
        datos_finales = datos
    else:
        datos_finales = datos_finales.merge(
            datos,
            on=["Fecha", "Hora"],
            how="outer"
        )

# Ordenar
datos_finales = datos_finales.sort_values(
    ["Fecha", "Hora"]
).reset_index(drop=True)

# ==========================================
# 5. GUARDAR RESULTADOS
# ==========================================

salida = CARPETA / "RAMA_CCA_2026_limpio.xlsx"

with pd.ExcelWriter(salida, engine="openpyxl") as writer:

    # Hoja con todos los contaminantes
    datos_finales.to_excel(
        writer,
        sheet_name="Datos_CCA",
        index=False
    )

    # Una hoja por contaminante
    for contaminante, datos in resultados.items():
        datos.to_excel(
            writer,
            sheet_name=contaminante,
            index=False
        )

print("\n================================")
print("PROCESAMIENTO TERMINADO")
print("================================")
print(f"Archivo generado: {salida}")
print(f"Total de registros: {len(datos_finales)}")
print("\nValores faltantes por contaminante:")
print(datos_finales.isna().sum())


# ==========================================
# 6. CONSTRUIR PERFILES HORARIOS
# ==========================================

import matplotlib.pyplot as plt

print("\nConstruyendo perfiles horarios...")

# Convertir las horas RAMA (1-24) a horas del día (0-23)
datos_perfiles = datos_finales.copy()

datos_perfiles["Hora_dia"] = datos_perfiles["Hora"] - 1

# Contaminantes que queremos analizar
contaminantes_perfil = ["O3", "NO", "NO2"]

# Comprobar que existan las columnas
for contaminante in contaminantes_perfil:
    if contaminante not in datos_perfiles.columns:
        raise ValueError(
            f"No se encontró la columna {contaminante}."
        )

# Calcular promedio y número de observaciones válidas
perfiles = (
    datos_perfiles
    .groupby("Hora_dia")[contaminantes_perfil]
    .agg(["mean", "count"])
)

# Asegurar que aparezcan las 24 horas, incluso si alguna
# no tiene observaciones válidas
perfiles = perfiles.reindex(range(24))

# Crear tabla sencilla con los promedios
promedios = perfiles.xs("mean", axis=1, level=1)

# Crear tabla con el número de observaciones
conteos = perfiles.xs("count", axis=1, level=1)

# Nombrar el índice
promedios.index.name = "Hora"
conteos.index.name = "Hora"

print("\nPromedios horarios:")
print(promedios.round(2))

print("\nNúmero de observaciones por hora:")
print(conteos)


# ==========================================
# 7. GENERAR GRÁFICAS
# ==========================================

CARPETA_GRAFICAS = CARPETA / "graficas_RAMA"
CARPETA_GRAFICAS.mkdir(exist_ok=True)

for contaminante in contaminantes_perfil:

    plt.figure(figsize=(10, 5))

    plt.plot(
        promedios.index,
        promedios[contaminante],
        marker="o",
        linewidth=2
    )

    plt.xticks(range(24))
    plt.xlabel("Hora del día")
    plt.ylabel("Concentración (ppb)")
    plt.title(
        f"Perfil horario de {contaminante} - Estación CCA"
    )

    plt.grid(True, alpha=0.3)
    plt.xlim(0, 23)
    plt.tight_layout()

    nombre_grafica = (
        CARPETA_GRAFICAS / f"perfil_horario_{contaminante}.png"
    )

    plt.savefig(nombre_grafica, dpi=300)
    plt.show()
    plt.close()


# ==========================================
# 8. GUARDAR PERFILES EN EXCEL
# ==========================================

salida_perfiles = CARPETA / "Perfiles_horarios_CCA.xlsx"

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
print("PERFILES HORARIOS GENERADOS")
print("================================")
print(f"Excel: {salida_perfiles}")
print(f"Gráficas: {CARPETA_GRAFICAS}")
