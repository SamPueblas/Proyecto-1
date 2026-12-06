# Parámetros para un escenario CDMX idealizado

Para el escenario CDMX no debes copiar datos reales directamente dentro de `Y_obs`. Las observaciones siguen siendo sintéticas.

Los datos reales se usan para construir un escenario químico razonable:

$$
\text{datos de CDMX}
\longrightarrow
\text{parámetros del modelo}
\longrightarrow
\text{nueva truth run}
\longrightarrow
\text{observaciones sintéticas}
$$

La idea es que la truth run tenga un régimen de emisiones y ozono parecido al de una ciudad como CDMX, sin afirmar que el modelo representa geográficamente a la ciudad.

# Qué investigar primero

## 1. Elige un periodo de referencia

Antes de bajar datos, define algo como:

```text
Periodo: marzo--abril
Tipo de día: días laborales
Región: Zona Metropolitana del Valle de México
```

La razón es que O$_3$ depende mucho de:

- estación;
- temperatura;
- radiación;
- horario;
- emisiones vehiculares.

Para ozono, primavera o temporada seca cálida suele ser una elección razonable, porque hay radiación alta y episodios de O$_3$ más claros.

No mezcles meses, años y estaciones sin justificarlo.

# 2. Emisiones: el parámetro más importante

En el modelo, las emisiones relevantes son:

```python
E_NOx
E_NO
E_NO2
E_ROC
```

| Parámetro | Qué representa |
|---|---|
| `E_NOx` | emisiones totales de óxidos de nitrógeno |
| `E_NO` | fracción emitida como NO |
| `E_NO2` | fracción emitida como NO$_2$ |
| `E_ROC` | compuestos orgánicos reactivos, precursores de O$_3$ |

La fuente principal es el Inventario de Emisiones de la ZMVM de SEDEMA:

- [Inventario de Emisiones de la ZMVM 2020](https://www.proyectos.sedema.cdmx.gob.mx/datos/biblioteca-detalle/inventario-de-emisiones-de-la-zona-metropolitana-del-valle-de-mexico-2020)
- [Presentación oficial del Inventario ZMVM 2020](https://www.sedema.cdmx.gob.mx/comunicacion/nota/presenta-sedema-inventario-de-emisiones-de-la-zona-metropolitana-del-valle-de-mexico-2020)

## Qué debes extraer del inventario

No necesitas todo el documento. Busca:

- emisión total anual de NOx;
- emisión total anual de COV;
- contribución de fuentes móviles;
- relación COV/NOx;
- si existe, distribución por alcaldía, municipio o sector;
- si existe, información de especiación NO/NO$_2$.

El dato más útil inicialmente es:

$$
\frac{\text{COV}}{\text{NOx}}.
$$

No importa tanto el valor absoluto en toneladas/año, sino la relación relativa entre precursores.

# 3. No copies toneladas/año directamente al modelo

No hagas esto:

```python
model.E_NOx = emisiones_en_toneladas_por_anio
```

porque el modelo usa unidades conceptuales:

```text
ppb por unidad de tiempo Lorenz
```

Para convertir exactamente toneladas/año a ppb/día necesitarías:

- área del dominio;
- altura de capa límite;
- volumen atmosférico;
- temperatura y presión;
- masa molar;
- tiempo de residencia;
- interpretación física de una celda del círculo L95.

Como L95-GRS no tiene una equivalencia geográfica real con CDMX, una conversión absoluta no sería defendible.

## Qué hacer en vez de eso

Usa una calibración relativa.

Define:

$$
E_{\mathrm{NOx}}^{\mathrm{CDMX}}
=
\alpha_{\mathrm{NOx}}
E_{\mathrm{NOx}}^{\mathrm{artículo}},
$$

y:

$$
E_{\mathrm{ROC}}^{\mathrm{CDMX}}
=
\alpha_{\mathrm{ROC}}
E_{\mathrm{ROC}}^{\mathrm{artículo}}.
$$

Mantén una relación aproximada:

$$
\frac{E_{\mathrm{ROC}}^{\mathrm{CDMX}}}
{E_{\mathrm{NOx}}^{\mathrm{CDMX}}}
\approx
\frac{\mathrm{COV}}{\mathrm{NOx}}
\text{ del inventario}.
$$

Después pruebas distintas combinaciones de:

```text
alpha_NOx
alpha_ROC
```

hasta que la truth run produzca concentraciones y ciclos diarios plausibles.

# 4. Concentraciones reales para calibrar la truth run

Usa RAMA/SIMAT para conocer rangos típicos y ciclos diarios de:

```text
O3
NO
NO2
```

Fuente oficial:

- [Consulta histórica de concentraciones RAMA/SIMAT](https://aire.cdmx.gob.mx/estadisticas-consultas/concentraciones/)
- [Red Automática de Monitoreo Atmosférico, RAMA](https://aire.cdmx.gob.mx/rama.php)
- [SINAICA, INECC](https://sinaica.inecc.gob.mx/index.php)

## Qué debes calcular con esos datos

Para el periodo elegido y una o varias estaciones:

- promedio horario de O$_3$;
- máximo horario típico de O$_3$;
- hora del máximo diario de O$_3$;
- promedio horario de NO;
- promedio horario de NO$_2$;
- relación NO/NO$_2$;
- rango típico de concentraciones.

No necesitas meter esos datos dentro de `Y_obs`.

Los usas como referencias para decir:

```text
La truth run tiene un máximo de O3 aproximadamente
en el rango observado en CDMX.

La truth run presenta O3 alto durante el periodo
de máxima radiación, como ocurre en los datos de RAMA.
```

# 5. Temperatura y radiación

La fuente adecuada es REDMET:

- [Red de Meteorología y Radiación Solar, REDMET](https://datos.cdmx.gob.mx/nl/dataset/redmet)

Busca:

- temperatura;
- radiación solar o UV;
- velocidad/dirección de viento, si quieres usarla como contexto;
- hora de salida y puesta de sol del periodo.

## Qué parámetro del código se relaciona con esto

| Elemento del código | Relación física |
|---|---|
| `T = 300.` dentro de `k1_def` | temperatura química |
| `k3t` | ciclo diario de fotólisis de NO$_2$ |
| `model.time` | hora usada para seleccionar `k3t` |

Pero no recomiendo modificar aún:

```python
k1_def
k3t
```

porque necesitarías una parametrización fotoquímica más completa para convertir radiación observada a una tasa de fotólisis.

Para el proyecto basta con:

- conservar el ciclo de `k3t` del artículo;
- verificar que el máximo de O$_3$ de tu truth run ocurra durante las horas de radiación;
- usar temperatura y radiación reales para justificar que el escenario se refiere a temporada de ozono.

# 6. Parámetros que dejaría fijos

No adaptes estos al inicio:

```python
F
G
conv
k2
k4
k5
k6
vdep
```

| Parámetro | Razón |
|---|---|
| `F` | controla el caos de Lorenz-95, no representa directamente el viento de CDMX |
| `G` | estructura conceptual de 40 celdas |
| `conv` | conversión temporal interna del modelo |
| tasas químicas | requieren unidades y mecanismo químico consistente |
| deposición | depende de superficie y meteorología; difícil justificar un único valor de CDMX |

Deja esos valores como parte del modelo original y menciona esa decisión como limitación.

# 7. ¿Necesitas modificar código?

No necesitas modificar `l95grs_release.py`.

Puedes cambiar emisiones desde tu script principal, antes del spin-up, porque son variables globales del módulo:

```python
model.E_NOx = ...
model.E_NO = ...
model.E_NO2 = ...
model.E_ROC = ...
```

Primero debes decidir los factores:

```text
alpha_NOx
alpha_ROC
```

No pongas valores arbitrarios todavía.

Una buena primera tabla de escenarios sería:

| Escenario | $\alpha_{\mathrm{NOx}}$ | $\alpha_{\mathrm{ROC}}$ |
|---|---:|---:|
| Artículo | 1.0 | 1.0 |
| NOx alto | 1.5 | 1.0 |
| COV alto | 1.0 | 1.5 |
| Ambos altos | 1.5 | 1.5 |

Eso te permite estudiar sensibilidad química antes de llamar a algo “CDMX”.

# 8. Producto que debes preparar antes de programar

Haz una tabla como esta en tu reporte o en un archivo Markdown:

| Parámetro | Valor del artículo | Fuente CDMX | Decisión para escenario |
|---|---:|---|---|
| `E_NOx` | 0.27 día$^{-1}$ | Inventario ZMVM | escalar mediante $\alpha_{\mathrm{NOx}}$ |
| `E_ROC` | 0.0235 día$^{-1}$ | Inventario COV | escalar mediante $\alpha_{\mathrm{ROC}}$ |
| `E_NO/E_NOx` | 0.9 | literatura o supuesto | conservar inicialmente |
| `E_NO2/E_NOx` | 0.1 | literatura o supuesto | conservar inicialmente |
| `k3t` | ciclo del artículo | REDMET/radiación | conservar inicialmente, justificar |
| `T` | 300 K | REDMET | usar como contexto, conservar inicialmente |
| `R` | valores del artículo | precisión instrumental | conservar para comparación canónica |

# Secuencia recomendada

1. Descargar inventario SEDEMA.
2. Obtener razón COV/NOx.
3. Elegir periodo y estación RAMA.
4. Obtener perfil horario de O$_3$, NO y NO$_2$.
5. Revisar temperatura/radiación REDMET.
6. Definir dos o tres escenarios de emisiones relativos.
7. Correr nueva truth run para cada escenario.
8. Elegir el escenario con ciclo de O$_3$ más plausible.
9. Generar observaciones sintéticas desde esa nueva truth run.
10. Ejecutar:

```text
corrida libre
ETKF L=0
IEnKS L=1
```

11. Comparar el impacto de una estación sintética:

```python
n_obs = 1
```

Eso sería el caso CDMX idealizado más defendible sin modificar el modelo original ni pretender una simulación operacional real.
