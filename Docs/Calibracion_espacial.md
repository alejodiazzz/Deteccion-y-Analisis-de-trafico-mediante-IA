# Calibración espacial de una cámara fija

VTIA estima la velocidad en km/h y la distancia entre vehículos en metros sobre un plano de calzada. La calibración queda desactivada hasta que se aporten medidas reales. Los YAML de líneas de conteo y el YAML métrico tienen propósitos distintos. No se asigna una escala física a las cámaras existentes.

## Preparar una referencia

Elegir una zona de pavimento plano visible y amplia. Medir dos lados consecutivos de un rectángulo real. Son válidas las esquinas de marcas viales cuyas dimensiones se conocen para ese lugar. No deducir la escala de un ancho de carril supuesto. Evitar puntos en techos de automóviles, postes, aceras elevadas o tramos con distinta pendiente. Tomar las medidas desde un levantamiento existente o mediante personal autorizado, sin entrar en tráfico activo.

Una homografía por sí sola no corrige la distorsión de la lente. Si se rectifica la imagen, tanto las referencias como el análisis deben usar esa misma rectificación. Repetir el procedimiento después de mover la cámara, recortar, cambiar zoom o resolución. Dos videos con idénticas dimensiones pueden tener encuadres diferentes.

## En el tablero

1. Abrir el tablero con `python -m streamlit run app/dashboard.py`, seleccionar un video y entrar en **Incidentes**.
2. Activar **Analizar trayectorias con ByteTrack** y **Calibrar la calzada para medir km/h y metros**. Elegir un fotograma despejado.
3. Seleccionar **Zona** y marcar los cuatro vértices recorriendo el perímetro. Cerrar la zona. Los lados 1–2 y 2–3 son adyacentes. Evitar cruzar diagonales.
4. Introducir el identificador del encuadre y las dos longitudes medidas en metros. El punto 1 es el origen. El eje X sigue el lado 1–2 y el eje Y, el lado 1–4.
5. Activar **Comprobar una distancia independiente** y trazar una línea entre otras dos referencias del suelo. Introducir su longitud real y registrar el error absoluto y relativo. Repetir cerca y lejos de la cámara. Con cuatro correspondencias, un error de ajuste casi nulo no demuestra precisión.
6. Descargar el YAML y confirmar que el encuadre coincide. Pulsar **Revisar incidentes** si no hay trayectorias en la sesión. Para reutilizar la calibración, cargar el YAML y comprobar el contorno sobre la imagen.
7. Seleccionar un vehículo y tramo o un par de identificadores. Descargar las dos tablas. No hace falta un accidente confirmado para obtener las mediciones.

## Archivo de cámara

El YAML contiene `camera` como identificador, `resolution` como lista de ancho y alto en píxeles, `pixels` como lista de pares [u, v] y `meters` como lista de pares [X, Y] en el mismo orden. La carga permite cuatro o más correspondencias medidas en un único sistema cartesiano. Las coordenadas geográficas en grados necesitan una conversión anterior a un sistema métrico local. El ejemplo siguiente es exclusivamente sintético.

~~~yaml
camera: synthetic
resolution: [640, 480]
pixels: [[160, 440], [480, 440], [400, 120], [240, 120]]
meters: [[-8, 0], [8, 0], [8, 40], [-8, 40]]
~~~

Se valida la resolución, la geometría, la ausencia de coordenadas repetidas, la invertibilidad y que el horizonte no atraviese los puntos. La zona válida es la envolvente convexa de las referencias. Un ajuste con error cuadrático medio superior al 5 % de la diagonal del rectángulo envolvente métrico se rechaza como control técnico. Este umbral no equivale a una garantía metrológica.

## Uso con videos y trayectorias guardadas

Usar el archivo de calibración de la cámara correspondiente y sustituir las rutas de ejemplo. La primera orden ejecuta modelos y seguimiento. La segunda calcula solo métricas con el archivo de trayectorias ya generado.

~~~powershell
python -m vtia.cli review-incidents camara.mp4 --calibration camara.yaml --out outputs/medicion
python -m vtia.cli measure-ground camara.mp4 outputs/medicion/tracks/camara.csv --calibration camara.yaml --hz 4 --out outputs/recalculo
~~~

Usar la frecuencia solicitada durante la detección. El video debe corresponder a las trayectorias, con el mismo nombre base. El análisis temporal usa el índice de fotograma dividido por los FPS del archivo y presupone cadencia constante. Evitar videos acelerados, de frecuencia variable o con cortes. El primer comando escribe en `ground/` dentro de la salida y el segundo escribe directamente en la carpeta solicitada. Conservar carpetas separadas para distintas corridas.

| Archivo | Interpretación |
|---|---|
| `*.ground.csv` | Fotograma, tiempo, ID de ByteTrack, tramo, clase, X e Y en metros, km/h y duración efectiva de la ventana |
| `*.distances.csv` | Fotograma, segundo, dos identificadores y distancia euclídea en metros |
| `*.camera.yaml` | Copia de las referencias que se utilizaron |

## Cálculo y límites

`vtia/domain/ground_plane.py` estima la matriz de homografía con OpenCV. Multiplica el vector [u, v, 1] por la matriz y divide las dos primeras coordenadas por la tercera. El punto de apoyo aproximado es el centro inferior de la caja. Se omiten proyecciones fuera de la zona y se interrumpe allí el historial de velocidad.

`vtia/application/ground_metrics.py` toma el desplazamiento recto entre dos posiciones del mismo ID y tramo, lo divide por los segundos transcurridos y multiplica por 3,6. Busca una ventana cercana a 0,6 segundos con tres observaciones como mínimo y duración de al menos 0,4 segundos. Una celda vacía significa evidencia insuficiente. Un cero es una estimación de inmovilidad. Los cambios de clase, saltos de tamaño y pérdidas prolongadas separan tramos. Una curva puede hacer que el desplazamiento recto subestime el recorrido.

La distancia se calcula una vez por pareja en el mismo fotograma y solo cuando ambos apoyos están dentro de la zona. Describe separación entre apoyos estimados, no espacio libre entre parachoques ni distancia longitudinal por carril. Las gráficas unen mediciones disponibles. Consultar el CSV para comprobar los tiempos exactos. El número de parejas crece con el cuadrado del número de vehículos visibles. Estas medidas son informativas y no modifican los criterios de confirmación o envío de alertas.

## Validación

`python -m pytest tests/test_ground_metrics.py -q` comprueba la proyección en perspectiva, el formato de cámara, cambios de resolución, puntos inválidos, huecos, identidades, inmovilidad, salidas de zona, controles redundantes y exportación. En la prueba sintética a 4 Hz se generaron nueve fotogramas, dos vehículos y 18 posiciones. Las 14 velocidades estimables fueron 36 km/h y las nueve separaciones fueron 5 m. No hay validación de campo. Para realizarla se necesitan distancias independientes y una referencia de velocidad sincronizada. Documentar errores por zona, vehículo y condición de visibilidad antes de interpretar valores en tránsito real.

## Perfil de riesgo

[Indicadores de riesgo vial](Indicadores_riesgo.md) explica el bloque risk del YAML, el carril orientado, el círculo de conflicto y el límite opcional. La demostración utiliza un plano ficticio.
