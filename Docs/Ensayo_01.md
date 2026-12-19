# VTIA · Evaluación de ensayo_01

Los dos archivos completo.json coinciden con el SHA-256 del paquete VTIA_Colab.zip. El registro original de prueba está en outputs/colab/ensayo_01/metricas.json. Las clases son Accident y overturned_vehicle. La segunda describe una postura y no permite inferir el instante de vuelco.

| Detector | Precisión | Sensibilidad | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Accidentes | 90,03 % | 88,70 % | 94,07 % | 69,13 % |
| Vehículos volcados | 92,15 % | 66,67 % | 66,64 % | 41,51 % |

La prueba de accidentes usa 890 imágenes. La de vuelcos usa 28 imágenes, 21 positivas procedentes de solo tres videos. La precisión de Ultralytics corresponde al punto de operación de su curva y no equivale a la precisión con un umbral fijo elegido en validación. El mAP resume la curva de precisión y sensibilidad y no mide el porcentaje de accidentes reconocidos por video.

## Comprobación en imágenes de vuelcos

Con IoU mínima de 0,50 y una sola correspondencia por referencia, el modelo original a 320 píxeles obtuvo 9 aciertos, 38 falsos positivos y 12 omisiones. Con los nuevos pesos y umbral 0,086 se obtuvieron 7, 2 y 14 respectivamente a 320 píxeles y 14, 3 y 7 a 640 píxeles. A 640 la precisión fue 82,35 % y F1 0,737. No se localizó la referencia en video173. La mejora a 640 combina cambios de resolución, entrenamiento y umbral. El conjunto se ha consultado en ensayos anteriores, por lo que conviene reservar nuevas escenas para una evaluación independiente.

## Revisión de video local

Desde el repositorio, con el entorno virtual activo, ejecutar

    python -m vtia.cli review-incidents data/samples/vehicles.mp4 --out outputs/revision_nueva

Los pesos se leen de outputs/colab/ensayo_01, configurable mediante --models. El comando crea un CSV con cajas y tiempos y un JSON por video. Los informes con el mismo nombre se reemplazan. La columna review marca la tercera coincidencia espacial consecutiva, con IoU mínima de 0,30 y muestreo aproximado de 4 Hz. No publica en MQTT.

La primera corrida usó 0,50 para ambos modelos. La segunda usó los máximos de F1 de las curvas de validación, 0,36 para accidentes y 0,086 para vuelcos. Las columnas cuentan marcas de revisión, no incidentes distintos.

| Video | Accidente 0,50 | Vuelco 0,50 | Accidente 0,36 | Vuelco 0,086 |
|---|---:|---:|---:|---:|
| vehicles | 0 | 0 | 0 | 0 |
| video173 | 1 | 0 | 4 | 0 |
| video181 | 2 | 0 | 2 | 1 |
| videox8_2 | 7 | 0 | 8 | 6 |
| videox_test_F10 | 0 | 0 | 0 | 0 |
| videox_test_F11 | 0 | 0 | 0 | 0 |
| videox_test_T10 | 0 | 0 | 1 | 0 |
| videox_test_T11 | 1 | 0 | 2 | 2 |

En outputs/incident_review/validation/candidatos.jpg se muestra cada marca de la segunda corrida. La letra a indica accidente y r indica vuelco. En videox8_2 el detector señaló repetidamente el mismo camión volcado y marcó como accidentes otros camiones que circulaban. En video181 se ve la furgoneta de costado a los 5,6 segundos. No se dispone de una referencia temporal completa para estimar sensibilidad por evento o demora. Las muestras de tráfico normal son demasiado breves para estimar falsas alarmas por hora. Mantener el uso exclusivamente para revisión humana.
