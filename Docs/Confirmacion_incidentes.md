# Confirmación y agrupación de incidentes

Para usar la versión actual consulta el [modo estricto de E10](E10_impacto_moto.md) y la [guía del reproductor de E12](E12_video_anotado.md). El tiempo de confirmación se mide en el JSON del evento. El primer recuadro del video procesado puede aparecer antes de esa confirmación.

La unidad de salida es una hipótesis para revisión humana por video y zona de imagen. El sistema no determina gravedad, no verifica que hubo impacto y no envía mensajes MQTT. Se presupone una cámara fija. Los cortes, el zoom y el movimiento de la cámara pueden alterar las asociaciones.

## Uso local

En el tablero, seleccionar un video y abrir **Incidentes → Revisar incidentes**. La pestaña muestra las marcas iniciales, una tabla de incidentes y un selector para reproducir la escena desde aproximadamente dos segundos antes. El desplegable conserva todas las marcas originales, incluso cuando no queda ningún incidente. Los botones descargan el CSV de detecciones y el JSON agrupado. Si se cambia de video, descargar primero los resultados que se quieran conservar.

~~~powershell
python -m streamlit run app/dashboard.py
python -m vtia.cli review-incidents data/samples/vehicles.mp4 --out outputs/revision_nueva
~~~

La consola conserva el CSV y el resumen con los campos anteriores. Agrega el campo `incidents` al resumen y un archivo `<video>.incidents.json`. Cada fila incluye identificador local, comienzo del tramo estable, instante de confirmación, última señal asociada, caja de referencia, evidencia inicial, modelos observados, máximos de confianza y número de tramos agrupados. Los tiempos se expresan en segundos desde el inicio. Un mismo ID en dos videos distintos no implica que sea el mismo evento.

Para recalcular con las cajas del ensayo 01 sin repetir la inferencia, cada CSV debe tener junto a él su JSON con frecuencia de muestreo y recuentos originales.

~~~powershell
$files = Get-ChildItem outputs/incident_review/validation/*.csv | ForEach-Object FullName
python -m vtia.cli confirm-incidents @files --out outputs/confirmation
~~~

## Reglas de decisión

1. Ordenar por tiempo porque la inferencia escribe por lotes y por modelo. Conservar un voto por detector en cada región del fotograma. Fusionar cajas con IoU de al menos 0,50.
2. Asociar observaciones consecutivas de forma uno a uno, comenzando por la mayor IoU y exigiendo 0,30. Interrumpir la trayectoria si la separación supera el mayor valor entre 0,8 segundos y 1,1 periodos de muestreo.
3. Conservar hasta 2,5 segundos de evidencia. Exigir una IoU de al menos 0,45 entre la caja inicial y la actual y un desplazamiento del centro de hasta un cuarto del lado menor inicial. Se mide estabilidad aparente de la caja, no velocidad física ni desaceleración. La asociación es independiente de ByteTrack.
4. Requerir tres muestras como mínimo, un intervalo de 0,9 segundos y una cobertura de al menos el 55 % de las muestras esperadas. Si coinciden ambos modelos en al menos tres observaciones, cubren la mitad del tramo y su coincidencia abarca 0,75 segundos, se acepta evidencia conjunta.
5. Para un solo modelo exigir 1,5 segundos, presencia en tres muestras como mínimo y en al menos el 75 % del tramo. La mediana de confianza debe alcanzar 0,45 para accidente o 0,20 para vuelco. Estos valores se aplican después de los umbrales de inferencia.
6. Mantener una sola ficha en la zona. Si se pierde la asociación, exigir confirmación otra vez y reutilizar el incidente cuando la última señal sea de hace 12 segundos o menos y la IoU con su caja de referencia alcance 0,40. Un nuevo video comienza sin historial.

Los umbrales se eligieron explorando ocho videos de desarrollo. Dos eventos próximos pueden fusionarse. Una oclusión larga o un cambio grande de encuadre pueden dividir uno solo. Una marca original indica tres cuadros consecutivos por modelo. El agrupador examina todas las cajas y no solo esas marcas. Por eso una reducción de avisos no es una estimación de la tasa de falsos positivos.

## Evaluación local

| Video | Marcas originales | Incidentes | Confirmación en segundos |
|---|---:|---:|---:|
| video173 | 4 | 1 | 24,267 |
| video181 | 3 | 1 | 7,467 |
| videox8_2 | 14 | 1 | 15,360 |
| videox_test_T10 | 1 | 0 | Sin confirmación |
| videox_test_T11 | 4 | 1 | 11,040 |
| videox_test_F10, F11 y vehicles | 0 | 0 | Sin confirmación |
| **Total de desarrollo** | **26** | **4** | |
| videox_test_T12 | 3 | 1 | 10,800 |
| videox_test_F12 | 2 | 0 | Sin confirmación |

En los ocho videos iniciales hubo 84,6 % menos avisos para revisar. En el camión de videox8_2 se reunieron las reapariciones del mismo vehículo. T10 está etiquetado con accidente y su única marca no pasó el filtro. Su secuencia queda accesible para revisión manual. Los dos clips adicionales se procesaron con los criterios ya fijados. F12 es un control normal y T12 contiene un accidente. No forman una validación estadística suficiente.

Evidencia local en `outputs/confirmation`, con los dos clips adicionales bajo `independent` y una vista de los cinco candidatos en `evidence.jpg`. Para la siguiente evaluación se necesitan tiempos reales de impacto, identificación del vehículo y horas de circulación sin incidentes. Medir por separado omisiones, duplicados por incidente, falsas alarmas por hora y demora desde el inicio real.

## Pruebas

`tests/test_incident_confirmation.py` verifica coincidencia entre modelos, señales débiles, movimiento, muestras dispersas, recuperación tras oclusión, zonas separadas, expiración, orden de tiempo y reproducción del CSV sin cambios. La batería específica de esta etapa pasó 48 pruebas. Streamlit AppTest comprobó la carga de la pestaña y la visualización del informe T12 con tres marcas y un incidente.


## Movimiento con ByteTrack

La versión posterior añade evidencia de movimiento a las reglas visuales anteriores. El detector general YOLO26n identifica automóviles, motocicletas, buses y camiones sobre los mismos lotes y tiempos que los dos detectores especializados. Se usa confianza mínima 0,10 y ByteTrack con track_thresh 0,25 a frecuencia efectiva de muestreo. Las identidades solo son locales a cada ejecución y video.

### Medidas por trayectoria

1. Se registra el centro inferior de la caja. Se requieren cinco observaciones como mínimo y dos intervalos consecutivos próximos a 0,55 segundos, con al menos dos pasos y 0,40 segundos por intervalo.
2. La velocidad es desplazamiento en píxeles dividido por el tiempo real. Se divide además por la mediana de la altura de las cajas de la ventana para expresarla en alturas aparentes por segundo (H/s). No equivale a km/h. Se omiten alturas inferiores a 12 píxeles o variaciones superiores al doble en la ventana.
3. La desaceleración es la velocidad normalizada anterior menos la actual, dividida por la distancia temporal entre los puntos medios de ambos intervalos. Un resultado positivo significa pérdida de velocidad aparente. El ángulo entre los dos vectores se informa en grados de 0 a 180 cuando ambas velocidades alcanzan 0,35 H/s.
4. Un cambio de clase, un salto de ancho o alto superior al factor 1,65 o un hueco mayor al máximo entre 0,35 s y 1,55 periodos inicia otro tramo. Los gráficos separan esos tramos. Estos controles no compensan giros, zoom o vibración general de cámara.

### Uso en la confirmación

Se asocia cada región visual a una sola trayectoria del mismo instante por IoU mínima 0,30. Si no hay datos fiables se mantiene la regla visual. Si la región es estable y tiene suficiente cobertura, se examinan al menos tres mediciones consecutivas de un mismo ID y tramo, que cubran al menos 0,45 segundos sin huecos superiores a 0,50 segundos.

- Se aplaza la confirmación si el vehículo atraviesa la región a más de 0,65 H/s en toda esa secuencia sin frenada ni giro brusco.
- Una frenada requiere una velocidad previa mínima de 1 H/s, caída hasta el 35 % o menos y desaceleración mínima de 1,2 H/s².
- Un giro brusco requiere al menos 55 grados y velocidad previa de 0,8 H/s o más.
- Una de estas anomalías seguida de dos mediciones de 0,25 H/s o menos puede respaldar una señal visual débil. La cinemática por sí sola no genera incidentes. No se modifica la publicación MQTT.

Estos umbrales son experimentales. La baja frecuencia de muestreo puede impedir la estimación. Mantener al menos 4 Hz para las pruebas, usar cámaras fijas y validar la escala con geometría de la calzada antes de informar magnitudes físicas.

### Ejecución y resultados

~~~powershell
python -m vtia.cli review-incidents data/samples/vehicles.mp4 --vehicle-weights yolo26n.pt --out outputs/revision_movimiento
python -m vtia.cli review-incidents data/samples/vehicles.mp4 --visual-only --out outputs/revision_visual
python -m scripts.incident_tracks_eval
python -m scripts.incident_tracks_eval --cached
~~~

Las dos últimas órdenes reproducen el ensayo local de diez videos con los CSV históricos y requieren sus fuentes y rutas originales. La primera calcula las trayectorias, la segunda reutiliza las ya calculadas. El comando confirm-incidents reconoce automáticamente las trayectorias en informes nuevos cuyo JSON contiene bytetrack habilitado.

- tracks/<video>.csv contiene índice de fotograma, tiempo, ID, clase, confianza y caja.
- motion/<video>.csv contiene las mediciones válidas por ID y tramo. La ausencia de medición no indica velocidad cero.
- El JSON de incidentes incorpora motion con una medición representativa, o null si no existe. La medición puede ser posterior a la confirmación visual. El campo evidence conserva el motivo inicial y permite distinguir braking_stop y turn_stop.
- En el panel se pueden seleccionar el vehículo y el tramo, examinar el recorrido, las series de velocidad y desaceleración y descargar ambos CSV.

En T12 se verificó la ruta completa con 92 muestras, 3 marcas y un incidente a los 10,8 s. La trayectoria 12 se separó en segmentos y el segundo corresponde al automóvil. La señal se mantuvo por coincidencia de los dos modelos visuales. En T10 el vehículo ya aparecía casi inmóvil. No se infirió un impacto anterior. Véase [comparación de los diez videos](Experimentacion_VTIA.md#e7--cambia-la-confirmación-al-añadir-movimiento).


## Medición métrica opcional

La [calibración espacial](Calibracion_espacial.md) permite estimar km/h y separación entre apoyos sobre la calzada. Los criterios de confirmación permanecen en unidades de imagen.
