# Clasificación experimental de postura de vehículos

Desde la raíz del repositorio, con el entorno virtual activo y yolo26n.pt local, ejecutar

    python -m scripts.rollover
    python -m scripts.score_rollover ruta/al/recorte.jpg

El segundo comando espera un vehículo previamente localizado y recortado. El margen positivo indica posible vuelco. No es una probabilidad. No genera alertas.

## Muestra y evaluación

Se seleccionaron manualmente fotogramas del subconjunto train del archivo local TAD-benchmark, sin utilizar el test oficial. configs/rollover.csv identifica el archivo, la fracción de duración medida en fotogramas y la caja en una vista de 190 × 120. Las etiquetas son una primera interpretación visual, pendiente de segunda revisión. Se agruparon side e inverted frente a upright. La postura no indica por sí misma si hubo un accidente en el intervalo observado.

Se congeló YOLO26n como extractor de características y se ajustó un clasificador lineal regularizado. En cada una de 11 rondas se reservó una pareja de recortes, dejando fuera del ajuste todos los ejemplos de los videos de esa pareja. Se obtuvieron 7 verdaderos positivos, 4 omisiones, 2 falsos positivos y 9 verdaderos negativos. La selección manual, la muestra pequeña y los rótulos de algunos videos limitan la interpretación. No se descartaron duplicados entre archivos distintos mediante comparación automática.

En outputs/rollover, audit.jpg reúne los positivos a la izquierda y los controles a la derecha. validation.csv contiene las predicciones fuera de cada ajuste. posture.npz se ajustó finalmente con los 22 recortes para ensayos posteriores.

## Próxima validación

Revisar las etiquetas con otro observador, ampliar con vehículos normales de tráfico continuo y situaciones difíciles como curvas, oclusiones y cámaras inclinadas. Separar incidentes y cámaras entre particiones. Medir cuántos vehículos volcados localiza el detector antes de clasificar los recortes. Anotar inicio del giro y postura final por separado. Validar alertas por hora y demora en video continuo antes de habilitar cualquier comunicación operativa.

## Segunda fase experimental · análisis de video

Esta fase amplía la muestra inicial a 13 parejas de referencia. Los resultados de 11 parejas corresponden al ensayo anterior. Los archivos nuevos se guardan en outputs/rollover/expanded. La ejecución no publica mensajes MQTT.

Se revisaron 319 recortes por similitud visual alrededor de los 26 fotogramas de referencia. Hay 160 recortes volcados y 159 sobre ruedas. Se agregaron 83 recortes de tráfico normal de las trayectorias locales TAD de entrenamiento. En total son 402 recortes de 40 archivos de video. Los fotogramas vecinos están correlacionados. Las etiquetas son preliminares y se revisaron en mosaicos.

El modelo promedia características por referencia, conserva cada control de tráfico y equilibra el peso de las clases. Se excluye la pareja completa o el grupo de videos de control al evaluar. En validación cruzada se identificaron 10 de 13 referencias volcadas. Se marcaron por error 3 de 13 referencias sobre ruedas y 5 de 83 controles adicionales. Las imágenes seleccionadas no representan la prevalencia de vuelcos en tráfico real.

### Reproducción en PowerShell

Con el entorno virtual activo, el archivo TAD extraído y las trayectorias locales de entrenamiento disponibles, ejecutar desde la raíz del repositorio.

    python -m scripts.expand_rollover
    python -m scripts.rollover_controls

Revisar review.jpg y controls.jpg. Guardar las filas aceptadas de candidates.csv en reviewed.csv dentro de la misma carpeta. En este ensayo se conservaron las 319 filas y los 83 controles. Los recortes de referencia usan coordenadas sobre 570 × 360 y los controles usan píxeles del original.

    python -m scripts.train_rollover
    python -m scripts.review_rollover_video ruta/al/video.mp4
    python -m scripts.replay_rollover outputs/rollover/expanded/video_tracks.csv

El último paso es opcional y reproduce el flujo óptico de videos locales TAD train procesados a 8 Hz. Conservar los nombres originales para la exclusión por grupo. Para videos nuevos se usa el ajuste completo. El programa escribe un CSV por nombre base y lo reemplaza si se vuelve a ejecutar con el mismo nombre. El margen no es una probabilidad.

### Interpretación y límites

YOLO26n localiza automóviles, buses y camiones. ByteTrack enlaza las cajas. Se omiten recortes menores de 32 píxeles en cualquier dimensión. Tres márgenes seguidos superiores a 0,15 generan possible_overturned. Para possible_roll_motion se requieren también tres márgenes negativos anteriores dentro de dos segundos y al menos dos mediciones con giro neto de 30 grados o más. El giro se estima con flujo óptico y ajuste robusto de una transformación afín parcial. Es rotación de imagen y puede deberse a otras maniobras. Una pérdida de identidad puede ocultar la transición.

| Archivo | Candidatos de postura | Candidatos de giro |
|---|---:|---:|
| video149.mp4 | 1 | 0 |
| video166.mp4 | 1 | 0 |
| video181.mp4 | 2 | 0 |
| video24.mp4 | 2 | 0 |
| video48.mp4 | 24 | 0 |
| video9.mp4 | 0 | 0 |

Se usaron seis videos de desarrollo, con ajuste excluyendo su grupo. La revisión visual de review_events.jpg mostró falsas alarmas y repeticiones. Los umbrales se ajustaron durante el desarrollo. La prueba no mide sensibilidad por evento. El siguiente experimento requiere anotar el objeto, inicio y final del giro en videos independientes, evaluar pérdidas de seguimiento y contar duplicados por incidente. No activar despachos automáticos.
## Detector directo YOLO26n de vehículos volcados

El detector experimental busca una sola clase, overturned_vehicle. La anotación incluye vehículos de costado o invertidos. No identifica por sí sola el instante de un vuelco, otros tipos de accidente ni la gravedad. Se ejecuta en paralelo conceptual al análisis de postura y se invoca mediante un comando independiente. No envía alertas.

### Diseño del ensayo

Se usaron fotogramas completos de 36 archivos de TAD train. Se tomó un fotograma de cada dos entre las cajas revisadas y hasta dos fotogramas de cada video de tráfico normal. Los negativos proceden de videos normales para evitar usar escenas de accidente con otros vehículos volcados sin anotar. Se verificó que los 130 archivos de imagen tuvieran hashes distintos. Los fotogramas vecinos siguen estando correlacionados.

| Partición | Con vuelco | Controles | Casos de vuelco |
|---|---:|---:|---:|
| Entrenamiento | 56 | 29 | 8 |
| Validación | 9 | 8 | 2 |
| Prueba | 21 | 7 | 3 |

Los grupos 1 y 9 se reservaron para validación y 3, 6 y 10 para prueba. La separación es por archivo y grupo dentro de este experimento. Estos videos ya se usaron en la exploración anterior de posturas. No constituyen una prueba externa independiente.

Se ajustó YOLO26n durante 12 épocas en CPU con entrada de 320 píxeles, lote de 8, las primeras diez capas congeladas y AdamW. Se seleccionó best.pt mediante validación. La evaluación propia usó imágenes cuadradas con relleno y seleccionó el umbral 0,05 maximizando F1 en validación. Se aceptó una sola localización por caja de referencia con IoU de al menos 0,50. Las cajas adicionales cuentan como falsas detecciones.

En prueba se obtuvieron 9 aciertos, 38 cajas falsas y 12 omisiones. La precisión fue 19,1 %, la sensibilidad 42,9 % y F1 0,265. Se localizó el vehículo en al menos un fotograma de video181 y videox8_2. En video173 la coincidencia quedó por debajo del criterio. La muestra es demasiado pequeña para generalizar y el detector requiere revisión humana.

### Reproducción

Desde la raíz del repositorio, después de preparar las tablas reviewed.csv y controls.csv de la fase anterior, ejecutar en el entorno virtual del proyecto.

    python -m scripts.build_rollover_yolo
    python -m scripts.train_rollover_yolo
    python -m scripts.eval_rollover_yolo outputs/rollover/yolo/detector/weights/best.pt
    python -m scripts.detect_rollover_yolo outputs/rollover/yolo/detector/weights/best.pt ruta/al/video.mp4

Si Ultralytics crea una carpeta numerada en un nuevo entrenamiento, usar la ruta de pesos correspondiente. El análisis de video toma aproximadamente ocho imágenes por segundo y genera un CSV de cajas en píxeles con la marca review al tercer cuadro consecutivo de coincidencia espacial con IoU mínima de 0,30. Una interrupción puede producir avisos repetidos. Esta marca sirve para revisar candidatos y no equivale a un siniestro confirmado.

En los videos completos hubo 14 marcas en video173, 1 en video181 y 58 en videox8_2. La inspección de la primera marca, la de mayor puntuación y la última mostró repeticiones sobre el mismo camión, detecciones de texto y barreras, y una furgoneta aún sobre sus ruedas. Las 73 marcas no permiten estimar una tasa de accidentes. El archivo signals.jpg ilustra esa revisión y deja espacios vacíos cuando coinciden las muestras elegidas.
