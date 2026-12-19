# E10 · Choque entre motocicleta y automóvil

## Resultado del 19 de diciembre de 2026

La revisión visual del MP4 AQMJ…HMw muestra un choque alrededor del segundo 13,0. La referencia es aproximada. El archivo dura 26,733 s a 30 FPS y mide 720 × 1280. La prueba usa el video completo desde el primer fotograma, sin calibración métrica.

| Medida | Convencional | Estricto experimental |
|---|---:|---:|
| Incidentes para revisar | 3 | 1 |
| Falsas alarmas identificadas visualmente | 2 | 0 |
| Duplicados del choque | 0 | 0 |
| Confirmación correcta en el video | 19,20 s | 14,60 s |
| Diferencia respecto al impacto estimado | 6,20 s | 1,60 s |

El modo convencional confirmó las dos falsas alarmas en 2,133 y 11,467 s. La nueva hipótesis comienza durante la aproximación en 12,70 s. Ese instante no se cuenta como detección. La confirmación se produce cuando se acumula evidencia suficiente en 14,60 s. El recuadro verde de evidencia.jpg señala la detección auxiliar de la moto, el amarillo delimita el automóvil.

La ejecución local completa tardó 70,92 s incluyendo carga y ambas pasadas. El informe se escribe después del análisis. La latencia de entrega en vivo queda sin demostrar. El video se utilizó para desarrollar las reglas y es un caso de regresión. No permite estimar la tasa de acierto en otras cámaras.

El control TAD test/normal/videox_test_F10.mp4 de 9,96 s produjo ocho fotogramas con cajas de accidente y cero incidentes en ambos modos. Falta evaluar más negativos, accidentes independientes y posibles omisiones.

## Cinco cambios y sus límites

1. **Convergencia.** vtia/domain/rider_impact.py compara centros inferiores de cajas durante 0,30 a 0,65 s. Busca una moto vertical que se aproxime a un vehículo en movimiento y llegue a su zona proyectada. Las distancias se normalizan con alturas de caja. Se pueden confundir vehículos próximos por perspectiva.
2. **Posible caída.** Tras perder la moto vertical durante al menos 0,45 s, se requieren dos observaciones próximas de una moto o persona de aspecto horizontal. En esta prueba fue una caja de motocicleta de puntuación 0,106 en la confirmación. Es evidencia débil de apoyo. No se reconoció la postura corporal del conductor ni se entrenó un detector de lesiones.
3. **Falsas alarmas.** El modo estricto conserva las confirmaciones por movimiento, por ambos modelos y por vuelco. Las confirmaciones de accidente únicamente visuales quedan en el archivo de comparación. Esto puede ocultar colisiones reales sin evidencia suficiente. La preparación de negativos se describe abajo.
4. **Movimiento.** Se exige desplazamiento seguido de estabilidad durante al menos 0,35 s. La pasada convencional sigue usando ByteTrack. La auxiliar emplea asociación local por proximidad porque ByteTrack perdió la moto en la prueba inicial. No asigna un ID ficticio. Las hipótesis próximas del mismo episodio se agrupan en una ventana de cuatro segundos. Pueden confundirse dos sucesos cercanos.
5. **Muestreo.** La primera pasada procesó 101 fotogramas a 3,75 Hz. La auxiliar ejecuta YOLO26n con tamaño 960, umbral 0,08 y clases de persona, auto, moto, bus y camión. Pasa de unos 5 a 10 Hz ante motos y vehículos o conflictos pendientes. Aquí procesó 256 fotogramas, casi todo el clip a frecuencia alta. Requiere un archivo con cantidad de fotogramas conocida. No modifica los cinco indicadores métricos.

## Reproducción

En Streamlit selecciona el video en Incidentes, activa ByteTrack y **Confirmación estricta y análisis de motociclistas (experimental)**. Pulsa **Revisar incidentes**. La opción es voluntaria porque cambia la sensibilidad. El modo de solo detección visual es incompatible.

Desde la raíz con el entorno virtual activo, ejecuta en PowerShell

```powershell
$video = (Get-ChildItem ../AQMJ*.mp4).FullName
python -m vtia.cli review-incidents $video --out outputs/aqm_strict --strict-motion
python -m scripts.check_aqm
python -m vtia.cli review-incidents data/external/accidentes/extracted/TAD-benchmark/test/normal/videox_test_F10.mp4 --strict-motion --out outputs/control_strict
python -m pytest tests/test_rider_impact.py tests/test_incident_review.py -q
```

El archivo .baseline.json conserva las confirmaciones convencionales, .incidents.json contiene la decisión final y el JSON del video resume el muestreo. Los CSV de detecciones, pistas y movimiento pertenecen a la primera pasada. El comando confirm-incidents por sí solo no reproduce la segunda pasada. Usa directorios separados para conservar resultados.

scripts/check_aqm.py requiere un único MP4 AQMJ en el directorio superior. Comprueba un evento de accidente, el punto de referencia (300, 320) dentro de la caja y una diferencia de 0 a menos de 2 s respecto a 13,0 s. Genera outputs/aqm_strict/evidencia.jpg. Esas referencias solo se usan en la evaluación. Pasaron 85 pruebas seleccionadas de incidentes, riesgos y medición, incluidas cuatro pruebas nuevas sobre conflictos, evidencia insuficiente y agrupación.

## Negativos de entrenamiento

```powershell
python -m scripts.mine_traffic_negatives
python -m scripts.prepare_reviewed_negatives
```

Se examinaron tres posiciones por video (20 %, 50 %, 80 %) en los primeros 24 archivos ordenados de TAD train/normal. Se guardó el candidato de mayor puntuación por clip si alcanzó 0,36. Diez clips aportaron candidatos. Se revisó el mosaico y se seleccionaron bg10, bg16, bg18, bg38, bg46 y bg48. Se excluyeron bg3, bg34, bg44 y bg50 por ambigüedad, obras o luces. El segundo script exige que coincidan origen y fotograma de los seis seleccionados.

outputs/traffic_negatives contiene candidates.csv y reviewed/images/train junto con reviewed/labels/train. Las etiquetas vacías son exclusivamente para la clase accidente. En el siguiente entrenamiento deben mezclarse con ejemplos positivos y comprobar que las fuentes no se repitan en validación. No entrenar solo con negativos. No se cambiaron los pesos de ensayo_01. El video AQMJ y el control test/normal quedan fuera del entrenamiento.
