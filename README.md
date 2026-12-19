# VTIA — Video tracking e IA urbana

Prototipo que detecta, sigue y cuenta actores viales (peatón, bicicleta, motocicleta, automóvil, bus, camión) en video de cámara fija y genera reportes.

- Plan: [`Docs/Plan_de_Accion_VideoTracking.md`](Docs/Plan_de_Accion_VideoTracking.md)
- Avance: [`Docs/AVANCE.md`](Docs/AVANCE.md)

## Documentación de accidentes y volcamientos

- [Recuadros automáticos en el video analizado, descargas y pruebas E12](Docs/E12_video_anotado.md)
- [Cruce sintético y colisión omitida en E11](Docs/E11_cruce_sintetico.md)

- [Modo estricto experimental para choques con moto y prueba E10](Docs/E10_impacto_moto.md)

- [Cinco indicadores de riesgo vial y demostración sintética](Docs/Indicadores_riesgo.md)

[Calibración espacial de cámaras](Docs/Calibracion_espacial.md) · Velocidad estimada en km/h y distancia en metros para trayectorias de ByteTrack con referencias reales.

La pestaña Incidentes incluye [trayectoria, velocidad y desaceleración con ByteTrack](Docs/Confirmacion_incidentes.md#movimiento-con-bytetrack). Requiere el detector general local yolo26n.pt además de los dos pesos de Colab. Usar --visual-only en consola para comparar sin movimiento.

Desde la pestaña **Incidentes**, selecciona **Revisar incidentes** para agrupar señales de los dos modelos, consultar las marcas originales y descargar resultados. Ver [confirmación y revisión de incidentes](Docs/Confirmacion_incidentes.md).

- [Bitácora y decisiones](Docs/AVANCE.md)
- [Arquitectura, instalación y revisión local de videos](Docs/Arquitectura_VTIA.md)
- [Datos, anotaciones, particiones y paquete de Colab](Docs/Datos_VTIA.md)
- [Experimentos, resultados y limitaciones](Docs/Experimentacion_VTIA.md)

El comando experimental `python -m vtia.cli review-incidents` analiza videos con dos detectores y genera informes locales. Consultar el [ensayo 01](Docs/Ensayo_01.md) antes de interpretar las marcas como incidentes.

## Instalación (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Video de ejemplo (35 MB):

```powershell
mkdir data\samples
curl.exe -Lo data\samples\vehicles.mp4 https://media.roboflow.com/supervision/video-examples/vehicles.mp4
```

## Uso

### Tablero (lo más fácil)

```powershell
python -m streamlit run app\dashboard.py
```

Se abre en el navegador (http://localhost:8501). Solo es accesible desde el propio PC (`.streamlit/config.toml`), porque los videos pueden tener datos personales. El fondo animado es [upstream-fx](https://github.com/AmunM9/upstream-fx) (MIT), incluido en `app/static/` para no depender de internet. Ahí se sube o elige un video, se elige el punto de cámara y el modelo, y se presiona **Analizar**. Muestra conteos, gráficas, el video anotado, zonas y alertas, y permite descargar todo (PDF y CSV). Los resultados quedan en `outputs\dashboard\<video>\`.

**La anonimización es opcional y va después del análisis.** El video subido se guarda tal como llega (`data\uploads\<tamaño>\<video>`) y se analiza sobre los píxeles originales, que es lo que pide la evaluación: sobre la copia difuminada el detector pierde muchos peatones y buses. Después de **Analizar** aparece el botón **Anonimizar**: difumina cabezas, placas y conductores del video anotado (o del analizado, si no se generó el anotado) y escribe `<video>_anonimizado.mp4` y su hoja de control `_check.jpg` en la carpeta de resultados, para verlos en «Video» y bajarlos en «Descargas». Las personas y placas se buscan en el video original, no en el anotado, porque las cajas y etiquetas dibujadas las taparían. **El original queda guardado en `data\uploads\`**: bórralo cuando ya no se necesite si tiene datos personales (Ley 1581 de 2012). Un análisis nuevo borra el anonimizado anterior, porque ya no le corresponde.

### Publicar en Streamlit Community Cloud

1. En [share.streamlit.io](https://share.streamlit.io), **Create app** → repositorio de GitHub, rama, archivo `app/dashboard.py`.
2. En **Advanced settings**, Python **3.12**.
3. Community Cloud instala `app/requirements.txt` (las mismas dependencias, con torch solo-CPU) y los paquetes del sistema de `packages.txt` (librerías que necesita OpenCV).
4. Recomendado: en **Settings → Sharing**, dejar la app privada e invitar solo a los correos del equipo.

Allá la máquina tiene solo CPU: anonimizar y analizar tarda bastante más que en un PC con GPU, así que conviene subir clips cortos. Los modelos YOLO se descargan solos la primera vez. `rtdetr-l` y `faster_rcnn` pueden quedarse sin memoria. Ojo: el video original viaja a los servidores de Streamlit (fuera de Colombia) y queda allá hasta que la app se reinicie. Si eso no es aceptable para un video, hay que anonimizarlo antes en el PC servidor con `python -m vtia.cli anonymize`.

### Probarlo en Colab

[`notebooks/dashboard_colab.ipynb`](notebooks/dashboard_colab.ipynb) (en Colab: Archivo → Abrir cuaderno → GitHub) instala el proyecto en una GPU T4, prueba el conteo con un video de ejemplo y abre el tablero con un enlace temporal de [bore](https://github.com/ekzhang/bore). El enlace es público mientras el tablero esté encendido: no lo compartas y apágalo con la última celda.

### Modo continuo: ¿el nodo aguanta el ritmo de la cámara?

`watch` procesa un flujo (URL RTSP, índice de webcam) o un archivo a velocidad real, como lo haría un nodo, publica las alertas por MQTT apenas se disparan y una telemetría retenida cada 10 s, y al final mide si sigue el ritmo de la fuente:

```powershell
python -m vtia.cli watch data\raw\piloto_cruce.mp4 --point configs\points\sample_vehicles.yaml --max-seconds 20 --stride 3 --mqtt localhost:1883
```

Reporta los cuadros por segundo procesados, el retraso respecto a la fuente (mediana, p95, máximo y al final) y la latencia desde la captura hasta la publicación de cada alerta (sin contar las esperas de confirmación de las reglas, como el segundo de la colisión). Si el retraso final pasa de 1 s, dice que **no** aguanta: la acumulación crece sin límite.

Medido en este PC (CPU de escritorio, yolo26n, `piloto_cruce.mp4` a 1920×1080 y 30 fps, 20 s): sin saltar cuadros procesa 12,8 fps y se atrasa 27 s; con `--stride 3` (10 fps efectivos) aguanta con 0,07 s de retraso mediano, y una alerta tardó 0,08 s de la captura a la publicación. Eso es **cómputo y publicación en este PC, no la red ni una Raspberry Pi**: en el hardware real hay que repetirlo. Con `--stride` los tiempos de las alertas siguen siendo correctos, pero el seguimiento trabaja a menos cuadros por segundo (vehículos rápidos pueden perder la identidad). En un flujo en vivo real (RTSP) la fuente no espera: el retraso se manifiesta como cuadros viejos o descartados según el búfer de la cámara, así que `--no-pace` solo tiene sentido con archivos.

### Reglas de riesgo por trayectoria (nivel 2)

Además de contraflujo, horario restringido, clase prohibida, permanencia y aglomeración, el punto de cámara admite dos reglas que miran la trayectoria del objeto (`vtia/domain/behavior.py`):

```yaml
zones:
  - {name: carril_izq, polygon: [...], lane: true}
  - {name: carril_der, polygon: [...], lane: true, max_still_s: 20, still_classes: [car, bus]}
weaving: {classes: [motorcycle], min_changes: 3, window_s: 10}   # zigzagueo / invasión reiterada de carril
```

- **`lane_weaving`**: un objeto de las clases de `weaving` cambia entre zonas marcadas `lane: true` al menos `min_changes` veces en `window_s` segundos. Un carril solo cuenta tras 0,3 s dentro, para no contar el borde de la caja; el primer carril al que entra no es un cambio. Exige al menos dos carriles.
- **`stationary`**: un objeto queda dentro de una zona con `max_still_s` moviéndose menos de un cuarto del alto de su caja. **No conoce la fase del semáforo**: un carro esperando en rojo dentro de esa zona también la dispara. Conviene dibujarla donde detenerse es anormal (la caja de la intersección, no la fila antes de la línea de pare) o limitarla con `still_classes`.

Los umbrales son valores de partida sin calibrar. Las pruebas usan trayectorias sintéticas, y no hay videos con zigzagueo real para validar `lane_weaving`; `stationary` se probó sobre `piloto_cruce.mp4` y dispara con motos, bicicletas y peatones detenidos. Con 4 s en esa zona de prueba no disparó ninguna alerta de vehículos. El editor de puntos conserva estos campos y permite marcar «Carril» y «Detenido máx.»; `weaving` solo se edita en el YAML.

### Heurística de colisión (nivel 3, opt-in)

`collision: {}` en el YAML del punto activa `vtia/domain/collision.py`. Dispara `collision` (canal `alerta_critica`) cuando las **huellas en el suelo** (35 % inferior de las cajas) de dos objetos se tocan durante `contact_s` (1 s) y el más rápido, que iba al menos a `min_speed` (1,5 alturas de caja/s) justo antes del contacto, queda a menos de `decel_frac` (25 %) de esa velocidad. Que dos cajas se solapen no basta: una moto que pasa por delante de un carro (oclusión) o un carro que frena en una fila no la disparan.

**Es una regla empírica y, medida con accidentes reales, no discrimina.** Se probó con TAD (videos de vigilancia de autopistas, etiquetados por video, sin instante del choque; `scripts/eval_collision.py`, `dump_tracks.py`, `sweep_collision.py`): con los umbrales por defecto detectó 1 de 16 videos con accidente y dio falsa alarma en 1 de 16 normales. Se buscaron umbrales solo con 26 videos de accidente y 25 normales de entrenamiento (mejor: huella completa, superposición 0,15, velocidad 1,5, desaceleración 0,25, contacto 1,0 s: 6/26 contra 1/25); esa única configuración en la partición de prueba dio 2/16 contra 2/16, es decir, sin separación. Conclusión: con este detector y rastreador la heurística no sirve para decidir un nivel 3; se deja desactivada y no debe usarse sin calibrarla con clips propios de la cruce (motos, cámara distinta). Además, las etiquetas son por video, así que ni siquiera se sabe si las alertas acertadas caen en el momento del choque. Los «cero falsos positivos» en los videos piloto se obtuvieron ajustando sobre esos mismos videos. No detecta bloqueo prolongado de calzada.

### Alertas por MQTT y cuarto de control

`count` puede publicar cada alerta, a medida que se dispara, y un resumen de telemetría al terminar:

```powershell
python -m vtia.cli count data\samples\vehicles.mp4 --point configs\points\sample_vehicles.yaml --mqtt localhost:1883 --city tunja --node nodo01
```

**Usuario, contraseña y TLS.** Un broker real no debe aceptar conexiones anónimas ni sin cifrar. `--mqtt-user USUARIO` y `--mqtt-tls` (normalmente puerto 8883) los activan; la contraseña va solo en la variable de entorno `VTIA_MQTT_PASSWORD`, para que no quede en el historial de la terminal. El panel tiene los mismos campos (la contraseña se oculta). Si el broker rechaza las credenciales, el panel lo dice en vez de mostrar «Sin alertas pendientes», y `count` avisa que la telemetría no se envió pero conserva el resultado del análisis. Probado contra Mosquitto 2 en Docker con `allow_anonymous false`: con la contraseña correcta publica y recibe; con una mala o sin credenciales, no. TLS con certificado propio (CA personalizada) no está probado: usa las CA del sistema.

Tópicos `<ciudad>/<nodo>/<canal>`: `telemetria` (nivel 1, retenido), `alerta_riesgo` (nivel 2), `alerta_critica` (nivel 3) y `despacho` (decisión del operador). Las reglas de `domain/alerts.py` son nivel 2; el único nivel 3 es la heurística de colisión (abajo), que está apagada salvo que el punto de cámara la active. Un fallo del broker no detiene el análisis: se cuenta como alerta no enviada. Sin TLS ni usuario por ahora: usar solo en red local.

La pestaña **Cuarto de control** del tablero se conecta al broker, queda en reposo mientras no haya alertas y, cuando llega una, permite «Validar y reenviar» a policía, bomberos o urgencias (publica en `despacho`) o descartarla. Para probar sin hardware hace falta un broker, por ejemplo Mosquitto (`mosquitto -v`). Las alertas no se retienen en el broker: un panel que se abre tarde solo ve las que lleguen desde que se conecta (se pidió sesión persistente, pero no se pudo comprobar con un broker real).

### Comparar modelos

En el tablero, la pestaña **Comparar modelos** ejecuta YOLO26n, YOLO26s, RT-DETR-L y Faster R-CNN sobre el video y el punto elegidos. Solo afirma lo que los datos permiten:

| Además del video | Resultado |
|---|---|
| Nada | Cruces, objetos seguidos, velocidad y discrepancia entre modelos, sin ganador por precisión |
| Conteo manual (CSV) | Error de conteo por modelo y el mejor contando |
| Anotaciones CVAT (zip MOT 1.1) | Matriz de confusión de cada modelo, mAP, F1, HOTA, MOTA, IDF1 y el mejor detectando y clasificando |

El CSV lleva las columnas `class` (`pedestrian`, `bicycle`, `motorcycle`, `car`, `bus`, `truck`) y `manual`, y opcionalmente `line` y `direction` en todas sus filas. Un clip de la partición de prueba de `data/splits.csv` no se puede comparar con anotaciones, porque elegir un modelo con él invalidaría esa evaluación. El resultado vale para ese video y con umbrales sin calibrar. Los archivos quedan en `outputs\dashboard\<video>\comparison\`, y las detecciones se guardan en caché, así que repetir una comparación es casi inmediato.

### Consola

```powershell
python -m vtia.cli count data\samples\vehicles.mp4 --point configs\points\sample_vehicles.yaml --save-video
```

Escribe en `outputs\<video>\`:

| Archivo | Contenido |
|---|---|
| `report.pdf` | Reporte legible: conteos, composición, distribución temporal y pico, permanencia, alertas, anexo de calidad |
| `annotated.mp4` | Con `--save-video`: cajas por clase con ID, zonas, línea que se ilumina en cada cruce, conteos y alertas |
| `events.csv` | Un cruce por fila (cuadro, segundo, hora real si se conoce, ID, clase, línea, sentido) |
| `counts.csv`, `by_class.csv`, `by_interval.csv` | Totales por línea/sentido/clase, por clase y por intervalo de tiempo |
| `visits.csv`, `dwell.csv` | Visitas a cada zona y su permanencia |
| `alerts.csv` | Alertas: contraflujo, horario restringido, clase no permitida en zona, permanencia prolongada, aglomeración |

Opciones:
- `--model yolo26s.pt | rtdetr-l.pt | faster_rcnn` (por defecto `yolo26n.pt`)
- `--start "2026-10-15 07:05"`: hora real de inicio, si el nombre del archivo no sigue el protocolo (`P1_20261015_0705.mp4`)
- `--tracker botsort`, `--track-thresh 0.3` (por defecto 0,3 para yolo26n y 0,6 para los demás)
- `--dedup 0.7` (elimina cajas duplicadas de cualquier clase; apagado por defecto)
- `--conf 0.3` (confianza mínima del detector), `--out carpeta`

**Punto de cámara:** cada punto necesita su YAML en `configs/points/` con líneas (y opcionalmente sentido permitido), zonas con sus reglas y restricciones horarias. Ver los dos ejemplos comentados: `sample_vehicles.yaml` y `sample_people.yaml` (para `data\samples\people-walking.mp4`).

**Sugerir un punto automáticamente:** `python -m vtia.cli suggest-point VIDEO --out configs\points\<punto>.yaml` (o, en el tablero, «Sugerir punto de cámara»). Sigue los objetos durante los primeros 2 minutos (`--seconds`), agrupa los vehículos en flujos por dirección y calzada, y propone una línea de conteo por flujo, con su sentido permitido, una zona por calzada y zonas peatonales donde caminan varias personas. Deja junto al YAML una imagen `.png` con la propuesta sobre el video, para revisarla. Solo sirve con **cámara fija**: si la cámara se mueve, las trayectorias no corresponden a la vía. Es una propuesta: las zonas no traen reglas (`forbidden`, `max_dwell_s`, `max_occupancy`) y conviene ajustar las líneas a mano si hace falta. Con un video anonimizado en este proyecto reutiliza sus detecciones y tarda segundos.

**Dibujar o corregir un punto a mano:** pestaña «Dibujar punto» del tablero. Sobre un cuadro del video (elegible con el deslizador) se dibujan líneas de conteo (dos clics; la flecha marca el lado «hacia la derecha») y zonas (clic en cada vértice; se cierran con clic en el primero, doble clic o Enter). En «Mover / elegir» se arrastran vértices o figuras enteras y se borran con Supr; «Invertir línea» cambia la flecha de lado. El sentido de cada línea se deduce de su flecha (abajo = se acerca a la cámara, arriba = se aleja, o izquierda/derecha) y se puede cambiar a mano. Debajo se ponen el nombre, el sentido y el sentido permitido de cada línea, y las clases prohibidas, permanencia y ocupación máximas de cada zona. Puede partir en blanco o de un YAML existente, como el sugerido, para corregir solo lo que salió mal; conserva sus restricciones horarias. Al guardar valida el punto igual que al leer un YAML, escribe `configs\points\<nombre>.yaml` con su `.png` y lo deja elegido en «Punto de cámara».

### Preparar los datos propios (Fase 2)

Flujo completo, de la grabación a la evaluación (los nombres siguen el protocolo: `P1_20261015_0705_s0312.mp4`):

```powershell
# 1. Anonimizar (en el PC servidor, antes de que nada salga de él)
python -m vtia.cli anonymize data\raw --out data\anon
#    -> revisar a ojo cada data\anon\*_check.jpg y los videos; recién ahí borrar data\raw

# 2. Partición por sesión: prueba fija + 5 grupos para validación cruzada
python -m vtia.cli split data\anon --out data\splits.csv

# 3. Pre-anotación para CVAT (los anotadores solo corrigen)
python -m vtia.cli prelabel data\anon --out data\prelabels
#    -> en CVAT: crear una tarea por clip con el video anonimizado,
#       Actions > Upload annotations > MOT 1.1 > data\prelabels\<clip>.zip
#    -> corregir y exportar: Actions > Export task dataset > MOT 1.1 -> data\annotations\<clip>.zip

# 4. Validar inventario y anotaciones (no ejecuta inferencia)
python -m vtia.cli validate-dataset --videos data\anon --cvat data\annotations --out outputs\dataset_quality.json

# 5. Evaluar exclusivamente la prueba fija
python -m vtia.cli evaluate --cvat data\annotations --videos data\anon --splits data\splits.csv --partition test

# 6. Calibrar únicamente con un fold de validación (nunca con test)
python -m vtia.cli calibrate --cvat data\annotations --videos data\anon --splits data\splits.csv --partition fold1 --model yolo26n.pt

# 7. Ajuste fino: valida con fold1, entrena con los demás folds, excluye test
python -m vtia.cli train --cvat data\annotations --videos data\anon --splits data\splits.csv --fold 1 --name fold1
# Evaluar los pesos finales en la prueba fija
python -m vtia.cli evaluate --cvat data\annotations --videos data\anon --splits data\splits.csv --partition test --models outputs\train\fold1\weights\best.pt yolo26n.pt

# 8. Evaluar conteos manuales frente a conteos automáticos
python -m vtia.cli evaluate-counting --csv data\manual_counts.csv --out outputs\counting_eval
```

- La guía completa de validación de datos, particiones, evaluación y error de conteo está en [`Docs/Guia_Evaluacion_Cientifica.md`](Docs/Guia_Evaluacion_Cientifica.md).
- **Anonimización:** difumina la cabeza de cada persona, la placa de cada vehículo y el parabrisas de los vehículos grandes (≥ 250 px de alto), usando el mismo detector (YOLO26s, confianza 0,10). No guarda el audio. En los vehículos cercanos, un modelo de placas ([YOLOv11n de morsetechlab](https://huggingface.co/morsetechlab/yolov11-license-plate-detection), AGPL-3.0) y uno de caras ([YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), MIT) buscan la placa y el conductor reales cada 4 cuadros, y solo eso se difumina. Lo que no encuentran se cubre con franjas fijas. Se descargan solos a `models/`. Con `--no-refine` se usan solo las franjas (más rápido, difumina más del vehículo). Los parámetros están en `vtia/domain/privacy.py`.
- **Pre-anotación:** usa YOLO26x (fuera de la comparación, para no sesgar la referencia) y une jinete + vehículo en una sola caja, como pide la guía.
- **Regla del jinete (E2):** `--riders 0.4` en `count`, `evaluate` y `calibrate`.

### Reentrenar con MIO-TCD

[MIO-TCD](https://tcd.miovision.com/challenge/dataset.html) son imágenes de cámaras de tráfico fijas con cajas. Sirve para ajustar el detector; no tiene video ni IDs, así que no evalúa seguimiento ni conteo. Se usa la versión oficial de localización (3,7 GB, ~110.000 imágenes con anotaciones públicas):

```powershell
curl.exe -Lo data\MIO-TCD-Localization.tar https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar
tar -xf data\MIO-TCD-Localization.tar -C data
python -m vtia.cli train --mio-tcd data\MIO-TCD-Localization --sample 20000 --name mio_tcd --epochs 30
```

`--sample N` usa N imágenes al azar (sin él, todas). El 10 % va a validación; como MIO-TCD no dice de qué cámara es cada imagen, cuadros casi iguales pueden quedar a ambos lados y el mAP de validación sale optimista. **No usar** la copia de Roboflow `thesis-ltv3y/mio_tcd-f3kk4`: tiene una sola caja por imagen (las 7.242 de entrenamiento), así que enseña que los demás vehículos son fondo. `--mio-tcd` también acepta una exportación YOLO de Roboflow, por si aparece una copia completa.

**En Colab:** abrir [`notebooks/mio_tcd_colab.ipynb`](notebooks/mio_tcd_colab.ipynb) (en Colab: Archivo → Abrir cuaderno → GitHub). Descarga el dataset oficial al disco de Colab, entrena en la GPU guardando los pesos en Drive en cada época, permite reanudar si Colab se desconecta y, opcionalmente, evalúa en la prueba fija con material anonimizado de Drive.

Las clases se traducen según la guía de anotación: pickup → `car`; camión articulado y de unidad simple → `truck`. *Work van*, *motorized vehicle* y *non-motorized vehicle* se pintan de gris como regiones ignoradas (cambiar en `vtia/adapters/mio_tcd.py`). La validación de Ultralytics usa la parte separada de MIO-TCD; el resultado que cuenta se mide después en la prueba fija propia (`evaluate --cvat ... --partition test --models outputs\train\mio_tcd\weights\best.pt yolo26n.pt`). Esos pesos también pueden ser el punto de partida del ajuste con datos propios (`train --cvat ... --weights outputs\train\mio_tcd\weights\best.pt`).

> **Licencia:** CC BY-NC-SA 4.0 (la de Miovision rige aunque Roboflow muestre otra). Solo uso no comercial, hay que citar a Luo et al., *MIO-TCD: A new benchmark dataset for vehicle classification and localization*, IEEE TIP 2018, y los pesos entrenados con él heredan esas condiciones.

### Evaluar contra VisDrone2019-MOT (val)

```powershell
python -m vtia.cli evaluate --visdrone data\visdrone\VisDrone2019-MOT-val
```

Corre YOLO26n, YOLO26s, RT-DETR-L y Faster R-CNN (cambiar con `--models`), guarda sus detecciones en `outputs\eval\visdrone\detections\` (la segunda vez las reutiliza) y escribe `summary.csv`, `summary.json`, `summary.md` y `summary.pdf`, además de métricas por secuencia, clase y matriz de confusión para cada modelo. Acepta `--tracker`, `--track-thresh`, `--dedup` y `--riders`; con `--sequences` se evalúa solo un subconjunto; con valores distintos a los por defecto, el resumen se guarda con un sufijo (p. ej. `summary_botsort.md`).

Video de ejemplo con personas (para probar zonas y alertas):

```powershell
curl.exe -Lo data\samples\people-walking.mp4 https://media.roboflow.com/supervision/video-examples/people-walking.mp4
```

## Pruebas

```powershell
python -m unittest discover -s tests
```

## GPU AMD (opcional)

> Entrenar en la GPU AMD funciona con MIOpen desactivado (`vtia/adapters/yolo_training.py` lo hace solo): ROCm 7.2.1 en Windows no compila su kernel de normalización por lotes para entrenamiento.

En el PC servidor (Radeon RX 9060 XT, Windows 11) hay un segundo entorno, `.venv-rocm`, con PyTorch para AMD (ROCm 7.2.1). Necesita driver Adrenalin 26.2.2 o más reciente. Para recrearlo:

```powershell
py -3.12 -m venv .venv-rocm
$R = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
.venv-rocm\Scripts\pip install --no-cache-dir $R/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl $R/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl $R/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl $R/rocm-7.2.1.tar.gz
.venv-rocm\Scripts\pip install --no-cache-dir "$R/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "$R/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
"torch==2.9.1+rocm7.2.1`ntorchvision==0.24.1+rocm7.2.1" | Out-File -Encoding ascii .venv-rocm\constraints.txt
.venv-rocm\Scripts\pip install -c .venv-rocm\constraints.txt -r requirements.txt
```

Se usa igual que el entorno normal, cambiando `python` por `.venv-rocm\Scripts\python`. Los modelos usan la GPU automáticamente. El archivo de restricciones evita que pip reemplace el PyTorch de AMD.

## Estructura

```
vtia/
├── domain/        reglas puras, sin librerías externas
│   ├── classes.py      6 clases + mapeo de etiquetas (COCO y modelos ajustados)
│   ├── models.py       Detection, GroundTruth, Line, Zone, PointConfig, Visit, Alert, ...
│   ├── counting.py     cruce de línea, sentido, clase por mayoría
│   ├── zones.py        quién está en cada zona y cuánto tiempo
│   ├── alerts.py       reglas de alerta
│   ├── timeline.py     hora real desde el nombre del archivo
│   ├── privacy.py      qué difuminar: cabezas, placas, parabrisas
│   ├── splits.py       partición prueba / grupos, por sesión de captura
│   ├── evaluation.py   IoU, regiones ignoradas, emparejamiento, matriz de confusión, P/R/F1
│   └── postprocess.py  eliminación de duplicados, regla del jinete (E2)
├── application/   casos de uso
│   ├── ports.py           interfaces Detector y Tracker
│   ├── process_video.py   analizar un video (conteo, zonas, alertas)
│   ├── summary.py         agregados para el reporte
│   ├── evaluate.py        evaluar contra un dataset anotado
│   ├── anonymize.py       regiones a difuminar por cuadro (con retención)
│   └── postprocessed.py   detector con un paso de limpieza (dedup, jinetes)
├── adapters/      todo lo que toca librerías o archivos
│   ├── ultralytics_detector.py, faster_rcnn_detector.py   detectores
│   ├── mot_tracker.py           ByteTrack / BoT-SORT (paquete trackers)
│   ├── cached_detector.py       guarda y reutiliza detecciones
│   ├── video_io.py              leer video; escribir H.264 con ffmpeg (imageio-ffmpeg)
│   ├── annotated_video.py, anonymized_video.py   video anotado / anonimizado (+ hoja de control)
│   ├── yaml_config.py           configs/points/*.yaml -> PointConfig
│   ├── cvat_mot.py              CVAT MOT 1.1: escribir pre-anotaciones, leer exportaciones
│   ├── yolo_training.py         dataset YOLO + ajuste fino (Fase 4)
│   ├── report_files.py, table_files.py   CSV y Markdown
│   ├── pdf_report.py, charts.py, labels_es.py   reporte PDF
│   └── visdrone.py, coco_map.py, trackeval_metrics.py   evaluación
├── compose.py     arma los adaptadores y corre los casos de uso (lo comparten consola y tablero)
└── cli.py         consola: count, anonymize, prelabel, split, evaluate, calibrate, train
app/dashboard.py   tablero Streamlit (app/static/: fondo animado upstream-fx, MIT)
```

Regla de dependencias: `domain` no importa nada del proyecto fuera de sí mismo; `application` solo importa `domain`; `adapters`, `compose.py` y los puntos de entrada pueden importar todo.

## CVAT (anotación)

Corre en el PC servidor, en `C:\Users\USER\cvat` (v2.78.0).

| Acción | Comando (en `C:\Users\USER\cvat`) |
|---|---|
| Encender | `docker compose up -d` |
| Apagar | `docker compose stop` |
| Crear administrador (una vez) | `docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'` |

Interfaz: http://localhost:8080

**Acceso del equipo por Tailscale:**
1. Los 3 instalan [Tailscale](https://tailscale.com/download) y entran a la misma red (el dueño del servidor invita a los otros dos).
2. En el PC servidor, crear `C:\Users\USER\cvat\.env` con la línea `CVAT_HOST=<IP de Tailscale del servidor>` y ejecutar `docker compose up -d`. Desde ese momento CVAT se abre en `http://<IP de Tailscale>:8080`, también en el propio servidor.
3. Si no carga desde otro PC, permitir el puerto 8080 en el Firewall de Windows del servidor.

**Etiquetas del proyecto** (en CVAT: Projects → + → Raw, pegar). `ignore` marca regiones que no se evalúan; ver `Docs/Guia_Anotacion.md`:

```json
[
  {"name": "pedestrian", "type": "rectangle", "attributes": []},
  {"name": "bicycle", "type": "rectangle", "attributes": []},
  {"name": "motorcycle", "type": "rectangle", "attributes": []},
  {"name": "car", "type": "rectangle", "attributes": []},
  {"name": "bus", "type": "rectangle", "attributes": []},
  {"name": "truck", "type": "rectangle", "attributes": []},
  {"name": "ignore", "type": "rectangle", "attributes": []}
]
```
