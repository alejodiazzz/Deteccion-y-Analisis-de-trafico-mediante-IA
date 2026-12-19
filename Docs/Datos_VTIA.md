# Inventario y preparación de datos de VTIA

El [registro de experimentos](Experimentacion_VTIA.md) indica qué muestra corresponde a cada resultado. La unidad de partición cambia según el origen. Nunca sumar recortes, cajas y videos como si fueran observaciones independientes.

## Fuentes y permisos

| Fuente | Uso en el proyecto | Evidencia y restricciones |
|---|---|---|
| TAD Benchmark | Reglas de colisión, trayectorias, posturas y vehículos volcados | Archivo local `data/external/accidentes/TAD-benchmark.zip`. El alcance de la licencia y el permiso de redistribución de videos no están acreditados en este inventario |
| AccidentDetection-9K | Detección de regiones de accidente y selección de vuelcos | [Registro de Mendeley Data, versión 2](https://data.mendeley.com/datasets/4x5my8gbcs/2). La ficha declara CC BY 4.0. El README del ZIP indica versión 1.0 y deja incompleto el DOI. Conservar esa distinción hasta cotejar el archivo con la publicación |
| MIO-TCD y VisDrone | Experimentos anteriores de clases viales y ajuste | Ver [MIO-TCD](Experimento_MIO_TCD.md) y [bitácora](AVANCE.md). No integran el paquete de detección de incidentes del ensayo 01 |
| Videos propios | Validación local prevista | Seguir el [protocolo de captura](Protocolo_Captura.md) y la [guía de anotación](Guia_Anotacion.md). Registrar permisos, tratamiento de rostros y placas, acceso y retención |

El material de AccidentDetection-9K procede de búsquedas de imágenes. Hay fotografías de prensa, marcas de agua, ilustraciones y escenas posteriores al choque. Verificar atribución y derechos de las imágenes antes de publicar ejemplos. Para distribuir el trabajo, priorizar código, manifiestos autorizados y métricas agregadas.

## TAD y las unidades de observación

El inventario local contiene 404 videos. Para evaluar la regla de colisión y el modelo temporal se usaron 83 secuencias con trayectorias almacenadas en `outputs/tracks`. Entrenamiento incluye 26 clips con accidente y 25 normales. Prueba incluye 16 de cada clase. La etiqueta describe el clip completo. No indica el instante ni la posición del impacto.

Para el estudio de postura se usaron videos de TAD train. Las primeras 11 parejas crecieron a 13. El archivo `configs/rollover.csv` registra video, fracción temporal, caja en una vista de 190 × 120, estado y grupo. Las clases `side` e `inverted` forman la clase positiva. `upright` describe una posición normal, incluso si hay daños.

- La propagación de cajas en una vista de 570 × 360 conservó 319 recortes alrededor de las referencias. Hubo 160 volcados y 159 sobre ruedas.
- Se añadieron 83 recortes de tráfico normal. Los 402 recortes proceden de 40 archivos. Los fotogramas vecinos comparten información.
- Para YOLO se eligieron fotogramas completos alternos entre los positivos revisados y hasta dos controles por video normal. El conjunto TAD resultante contiene 130 imágenes de 36 videos.

| TAD para detección directa | Positivos | Controles | Grupos con vuelco |
|---|---:|---:|---|
| Entrenamiento | 56 | 29 | 8 grupos |
| Validación | 9 | 8 | 1 y 9 |
| Prueba | 21 | 7 | 3, 6 y 10 |

La prueba de vuelcos sale de grupos reservados de TAD train. No corresponde a los 32 videos de TAD test de la regla temporal. Parte de estas escenas ya se había inspeccionado en etapas exploratorias.

## AccidentDetection-9K

El ZIP externo contiene documentación y un ZIP interno. `scripts/import_accident9k.py` usa identificadores cortos, conserva el nombre original y valida clase, coordenadas normalizadas, límites, lectura de imagen y asociación con la etiqueta. El manifiesto está en `data/external/accident9k/manifest.csv`.

| Paso | Entrenamiento | Validación | Prueba | Total |
|---|---:|---:|---:|---:|
| Archivo de origen | 6.308 | 1.801 | 893 | 9.002 |
| Copia local depurada | 5.979 | 1.772 | 890 | 8.641 |
| Exclusiones por similitud entre particiones | 1.820 | 243 | 0 | 2.063 |
| Paquete de Colab | 4.159 | 1.529 | 890 | 6.578 |

El importador contó 359 duplicados exactos y dos nombres sin etiqueta coincidente. Se comprobó que esas dos imágenes eran copias idénticas de archivos existentes. Las 361 exclusiones se cuentan una vez. En las 8.641 imágenes quedaron 9.478 cajas y 140 etiquetas vacías. Una etiqueta vacía se debe revisar antes de asumir que es un negativo fiable.

La segunda depuración calcula una huella perceptual con la transformada discreta del coseno sobre una imagen gris de 32 × 32. Excluye coincidencias con distancia de Hamming de hasta cuatro bits frente a particiones ya procesadas, primero prueba, después validación y por último entrenamiento. Solo afecta a la copia de Colab. Es un filtro aproximado entre particiones. Puede descartar fotos distintas y dejar otras tomas del mismo siniestro. Ver `outputs/accident9k/near_matches.csv`.

### Selección de vuelcos

La etiqueta de origen `Accident` cubre regiones de accidente. No distingue vuelcos. Se revisaron 44 candidatos por nombre y se eligieron 18. El clasificador de postura puntuó todas las cajas de las 5.979 imágenes locales de entrenamiento y usó la imagen completa si faltaba caja. Se conservó el mayor margen por imagen.

| Estado en ranking.csv | Imágenes | Uso |
|---|---:|---|
| candidate | 4.841 | Priorizar la inspección |
| low | 1.019 | Margen bajo, sin garantía de ausencia de vuelco |
| whole_frame | 101 | Sin caja, requiere localizar el vehículo |
| reviewed | 18 | Selección previa |

Se inspeccionaron visualmente 240 candidatos adicionales y se conservaron 13 en `configs/accident9k_reviewed.txt`. De los 18 anteriores, cuatro se excluyeron por similitud. Los 27 restantes aportan una caja cada uno. Se reutilizó la caja de accidente tras inspección visual, sin una segunda anotación independiente. No se asignó la clase de vuelco a los 4.841 candidatos.

## Reconstrucción del paquete

Trabajar desde la raíz del repositorio en un entorno separado para conservar las evidencias. El importador requiere un directorio de salida nuevo. Antes de empaquetar, reconstruir TAD siguiendo [Volcamientos](Volcamientos.md), incluida la generación de `outputs/rollover/yolo/dataset`, y disponer de `outputs/rollover/expanded/posture.npz` y `yolo26n.pt`.

~~~powershell
python -m scripts.import_accident9k "../AccidentDetection-9k An Annotated Road Accident Im.zip"
python -m scripts.review_accident9k
python -m scripts.export_accident9k_rollovers
python -m scripts.scan_accident9k
python -m scripts.check_accident9k_splits
python -m scripts.pack_accident9k gallery
~~~

Revisar los mosaicos, las cajas, los identificadores y las exclusiones antes de reutilizar las listas aprobadas. Si cambia la fuente, los identificadores secuenciales pueden apuntar a otras imágenes. Contrastar los hashes del manifiesto. La configuración local `tad_plus_9k.yaml` fue una versión intermedia y no representa el paquete final.

~~~powershell
python -m scripts.pack_accident9k pack
python -m scripts.verify_vtia_colab
~~~

El verificador actualiza la huella esperada en el [notebook](../notebooks/VTIA_Colab.ipynb). El ZIP incluye pesos iniciales, imágenes, etiquetas y manifiestos. Los pesos finales se guardan por separado en Drive. Conservar juntos el notebook y su ZIP. Regenerar el archivo puede cambiar la huella incluso si el contenido visual es equivalente.

| Tarea final | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| Accident | 4.159 | 1.529 | 890 |
| overturned_vehicle | 112 = 85 de TAD + 27 adicionales | 17 | 28 |

La suma de ambas tareas no representa un inventario único, ya que las 27 imágenes adicionales también proceden del conjunto general. Para el ensayo 01 el SHA-256 de `outputs/accident9k/VTIA_Colab.zip` es `84811fc00891e48f1720caf0e6e959a92308d57d38c44e5b795904889e0e7f44`. Coincide con los dos archivos `completo.json` del entrenamiento.
