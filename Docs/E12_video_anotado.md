# E12 · Ubicación y marcado automático de incidentes

**19 de diciembre de 2026** · Prueba de integración local de VTIA sobre el video real de [E10](E10_impacto_moto.md). Se reutilizó el mismo caso para verificar el reproductor. Esta prueba no aporta un accidente independiente a la evaluación del detector.

## Qué cambió

Inicialmente solo se podía saltar a un instante del video original. Después se añadieron la imagen marcada, la selección de incidente y dos clips de detalle. El acceso local con `?vista=accidente` abre la evidencia guardada de la moto. La versión final aplica los recuadros al archivo seleccionado sin depender de esa grabación.

| Acción | Resultado |
|---|---|
| **Analizar** con **Generar video anotado** activo | Ejecuta la revisión y pasa sus incidentes al video con seguimiento. Abrir **Análisis → Video**. Requiere un punto de cámara configurado. |
| **Incidentes → Revisar incidentes** | Muestra el video completo y permite descargar el MP4 marcado si hay confirmaciones. Sin confirmaciones muestra el original. |
| **Ubicación del incidente en el video** | Permite elegir el incidente y descargar el fotograma y el clip. La vista de aproximación requiere cajas iniciales disponibles. |

En la revisión independiente, si falla la codificación se muestra un error y el original sin recuadros. Hay que distinguir ese caso de un resultado con cero incidentes. Los videos marcados no incluyen audio. El archivo fuente se conserva. Anonimizar antes de compartir las evidencias.

## Regla de visualización

- Cada incidente confirmado recibe un recuadro amarillo con su ID y el texto ACCIDENTE o VOLCAMIENTO. Las marcas preliminares por sí solas no generan recuadros.
- En la reproducción se marca desde `start` hasta el mayor entre `last` y `confirmed + 2 s`, limitado por la duración del video. El marcado es retrospectivo. La alerta se contabiliza en `confirmed`.
- Cuando existen `approach_boxes`, se encuadran juntas antes de la confirmación. Después se usa la caja confirmada y, si existe, la de apoyo. Para eventos sin cajas iniciales se usa la zona confirmada desde el inicio.
- Las cajas señalan regiones estimadas en la imagen. Son fijas por etapa y pueden diferir de la posición del vehículo en movimiento. No representan coordenadas GPS ni el punto exacto de contacto.
- Se ajusta la escala al tamaño de salida y se recortan los bordes. Se admiten varios incidentes simultáneos. El dibujo se realiza después de la detección y no retroalimenta al modelo.

## Evidencia revisada

El análisis estricto volvió a producir un solo incidente. La aproximación se registró en 12,70 s, el impacto visual se estimó en 13,00 s y la confirmación llegó en 14,60 s. El último registro fue también a los 14,60 s, por lo que el recuadro termina a los 16,60 s. La demora estimada de 1,60 s corresponde al tiempo del video. El sistema procesa el archivo antes de mostrar el resultado.

| Instante revisado | Resultado observado |
|---|---|
| 11,00 s | Sin recuadro |
| 13,00 s | Recuadro en la zona de aproximación de la moto y el auto |
| 14,60 s | Recuadro en la zona confirmada con la moto y el auto |
| 19,00 s | Sin recuadro |

El [MP4 completo](../outputs/aqm_location/video_completo.mp4) contiene 802 fotogramas H.264, 720 × 1280, 30 FPS y 26,733 s. La inspección visual abarcó los cuatro instantes de la [secuencia comparativa](../outputs/aqm_location/secuencia.jpg). También se conservaron el [detalle del impacto](../outputs/aqm_location/detalle.jpg), el [clip de aproximación](../outputs/aqm_location/aproximacion.mp4) y el [clip de confirmación](../outputs/aqm_location/confirmacion.mp4). Son archivos locales de la ejecución. Pueden faltar en otra copia del repositorio.

## Pruebas y reproducción

Con el entorno virtual activo desde la raíz del proyecto se puede ejecutar la selección final de pruebas y después iniciar el tablero local.

```powershell
python -m pytest tests/test_incident_overlay.py tests/test_incident_location.py tests/test_rider_impact.py tests/test_incident_review.py tests/test_compose.py tests/test_incident_confirmation.py -q --tb=short
python -m streamlit run app/dashboard.py --server.address 127.0.0.1 --server.port 8503
```

1. Abrir la página principal en el puerto 8503, seleccionar el archivo original y desactivar el ejemplo sintético. Para reproducir E10 activar ByteTrack y la confirmación estricta en **Incidentes**. La calibración métrica es opcional.
2. Pulsar **Revisar incidentes**. Comparar el resultado con la secuencia de referencia y descargar el video completo. Para la prueba con conteo, elegir el punto de cámara, mantener **Generar video anotado** y pulsar **Analizar**.
3. Probar un video distinto y comprobar que el resultado anterior no aparece como suyo. En un clip sin eventos confirmados se espera ausencia de recuadros.

La primera etapa de ubicación pasó 10 pruebas. La selección ampliada pasó 28 e incluye casos anteriores. Los totales no deben sumarse. Se verificaron los controles de Streamlit, ambas vistas, las descargas y la revisión automática del archivo real mediante AppTest. El servidor del puerto 8503 mostró el texto actualizado. El MP4 inspeccionado proviene del flujo de Incidentes. Queda pendiente inspeccionar por separado la salida combinada de conteo y recuadros con otra cámara.

## Código y cierre operativo

- `vtia/domain/rider_impact.py` conserva las cajas iniciales de la moto y del automóvil.
- `vtia/adapters/incident_overlay.py` dibuja los intervalos y genera el MP4 completo. `vtia/adapters/annotated_video.py` y `vtia/compose.py` integran las marcas en el conteo.
- `app/incident_location.py`, `app/incident_view.py` y `app/dashboard.py` presentan los resultados del archivo seleccionado.
- Al cerrar la sesión se detuvieron los servidores y las dos ejecuciones de pruebas pendientes. Se verificó que los puertos 8501, 8502 y 8503 quedaron libres. El comando anterior sirve para iniciar una nueva sesión.
