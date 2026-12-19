# Guía técnica de VTIA

La [calibración espacial](Calibracion_espacial.md) añade proyección al plano de calzada tras el seguimiento. La escala métrica es opcional e independiente de los umbrales de incidentes.

Esta guía describe el estado al cierre del ensayo 01. Para rastrear decisiones y resultados, consultar la [bitácora](AVANCE.md), el [inventario de datos](Datos_VTIA.md) y los [experimentos](Experimentacion_VTIA.md).

## Qué ejecuta cada ruta

| Ruta | Entrada y componentes | Resultado y límite |
|---|---|---|
| Análisis de tráfico | Video de cámara fija, detector, seguimiento, líneas y zonas del punto | Conteos y reportes. La identidad es temporal y pertenece al seguimiento |
| Monitoreo continuo | Fuente de video, configuración del punto y reglas de comportamiento | Puede publicar mensajes por MQTT cuando se configura. La regla de colisión es opcional |
| Evaluación temporal | Trayectorias guardadas de TAD y etiquetas por video | Puntuación de accidente por clip. El modelo no localiza el instante del choque |
| Revisión de incidentes | Dos detectores YOLO independientes sobre el mismo fotograma | Cajas y marcas para inspección en CSV y resumen JSON. Sin despacho ni publicación MQTT |

El panel permite ejecutar los pesos del ensayo 01 desde la pestaña Incidentes. Es una revisión local bajo demanda. Ver [criterios de confirmación, formato de salida y reproducción](Confirmacion_incidentes.md). La revisión directa tampoco requiere que el detector de vehículos mantenga la identidad durante un vuelco.

## Preparar el entorno

Ejecutar en PowerShell desde la carpeta que contiene `vtia`, `scripts` y `requirements.txt`. Para una instalación nueva usar Python 3.12. Si existe el entorno local, basta con activarlo.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m vtia.cli --help
~~~

La configuración local utiliza Ultralytics 8.4.174. El paquete de entrenamiento de Colab fija la misma versión y usa la GPU del entorno remoto. La placa Raspberry Pi, su rendimiento, temperatura y latencia extremo a extremo quedan pendientes de medición. El tiempo de inferencia de la T4 no predice el rendimiento del nodo.

## Del fotograma al conteo

1. `vtia/adapters/ultralytics_detector.py` transforma la salida del detector en objetos `Detection`. El mapa de `vtia/domain/classes.py` conserva peatón, bicicleta, motocicleta, automóvil, bus y camión.
2. `vtia/adapters/mot_tracker.py` asocia observaciones mediante ByteTrack o BoT-SORT. Si cambia la identidad tras una oclusión, el conteo se puede duplicar y una regla temporal puede perder su historial.
3. `vtia/application/process_video.py` coordina el análisis. Las líneas, zonas y reglas se definen por punto. `vtia/adapters/yaml_config.py` interpreta el YAML.
4. `vtia/domain/alerts.py` aplica las reglas configuradas. La heurística de `vtia/domain/collision.py` exige aproximación, contacto de las partes inferiores de las cajas y desaceleración próxima al contacto. Un contacto entre cajas proyectadas no demuestra un impacto.
5. `vtia/application/watch.py` gestiona el modo continuo. Ver el [README](../README.md) para configurar el flujo y la mensajería. Mantener desactivada la regla experimental de colisión en uso operativo.

## Ejecutar los dos pesos del ensayo 01

Descomprimir el archivo de resultados de Colab bajo `outputs/colab/`, conservando una sola carpeta `ensayo_01`. El argumento `--models` apunta a la carpeta que contiene `accident` y `rollover`. Los archivos derivados y los pesos locales pueden estar excluidos de Git.

~~~text
outputs/colab/ensayo_01/
  metricas.json
  accident/weights/best.pt
  rollover/weights/best.pt
~~~

~~~powershell
python -m vtia.cli review-incidents data/samples/vehicles.mp4 --out outputs/revision_demo
python -m vtia.cli review-incidents data/samples/vehicles.mp4 --conf 0.5 --rollover-conf 0.5 --out outputs/revision_base
~~~

La primera orden usa los umbrales de validación del ensayo. La segunda reproduce el control común. Se pueden pasar varios archivos con nombres base distintos. Elegir una carpeta de salida nueva para conservar las corridas anteriores.

| Parámetro | Valor inicial | Interpretación |
|---|---:|---|
| `--hz` | 4 | Frecuencia solicitada. Se redondea el salto a fotogramas enteros |
| `--conf` | 0,36 | Umbral del modelo de accidentes |
| `--rollover-conf` | 0,086 | Umbral del modelo de vehículos volcados |
| `--out` | `outputs/incident_review` | Destino de los archivos por video |

`vtia/application/incident_review.py` comprueba que los modelos tengan una clase, respectivamente `Accident` y `overturned_vehicle`. Lee una sola vez el video, agrupa hasta cuatro imágenes y aplica ambos modelos a 640 píxeles con relleno cuadrado. Cada detector conserva su propia secuencia. `vtia/domain/incident_persistence.py` asocia cada caja con una sola caja previa por superposición, con IoU mínima 0,30. Marca la tercera observación consecutiva. Si se interrumpe la secuencia, un mismo vehículo puede generar varias marcas.

## Interpretar la salida

- El CSV guarda una fila por caja. `frame` es el índice original, `seconds` el tiempo aproximado, `task` identifica el modelo y `confidence` su puntuación. Las cuatro coordenadas delimitan el rectángulo en píxeles. `review=1` indica cuándo inspeccionar la secuencia.
- El JSON contiene duración, muestras procesadas, frecuencia efectiva, umbrales, fotogramas con cajas y marcas por tarea. Un CSV sin filas puede corresponder a un video procesado sin detecciones. Verificar `samples` en el JSON.
- Ante una marca, revisar el video antes y después del instante, comprobar el vehículo y registrar si es una repetición. No sumar marcas de ambos detectores como accidentes independientes.

## Verificación y diagnóstico

La revisión incluye por defecto un tercer modelo general, yolo26n.pt. Las dos tareas especializadas siguen siendo independientes. El detector general aporta las cajas vehiculares para ByteTrack, no un voto extra de accidente. El adaptador de seguimiento se ejecuta una vez por video en vtia/application/incident_tracks.py. La medición está en vtia/domain/vehicle_motion.py y la asociación en vtia/domain/incident_confirmation.py. Ver [opciones, unidades y formatos](Confirmacion_incidentes.md#movimiento-con-bytetrack). Para incluir las nuevas pruebas en la orden siguiente, añadir tests/test_vehicle_motion.py antes de -q.


~~~powershell
python -m pytest tests/test_incident_review.py tests/test_rollover_yolo.py tests/test_rollover.py tests/test_collision.py tests/test_temporal_accidents.py tests/test_accident9k.py -q
~~~

Si faltan pesos, revisar la extracción y el argumento `--models`. Si la clase no coincide, comprobar que no se intercambiaron las carpetas. Si el video no abre, verificar su ruta y decodificación. Para investigar un cambio de rendimiento, conservar resolución, frecuencia, versiones y umbrales junto con la salida. Las pruebas de software cubren lógica y contratos. La validez del modelo se examina por separado en el [informe experimental](Experimentacion_VTIA.md).

## Riesgo vial

[Indicadores de riesgo vial](Indicadores_riesgo.md). El módulo vtia/domain/road_risk.py procesa posiciones métricas por tramo de ByteTrack. vtia/application/ground_metrics.py exporta muestras y resúmenes. app/risk_view.py usa el mismo cálculo en Incidentes. La revisión de riesgos es independiente de la confirmación y del envío de avisos.
