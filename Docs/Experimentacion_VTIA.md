# Informe de experimentación de VTIA

**Corte del ensayo 01.** El objetivo fue determinar qué información aporta cada método para localizar accidentes y vehículos volcados en video de cámara fija. Los resultados permiten priorizar escenas para revisión humana. Sigue sin demostrarse la detección fiable del instante del siniestro.

## Cómo leer las medidas

- **Por video** se cuenta si hubo al menos una señal en todo el clip. Una señal en un momento equivocado puede parecer un acierto.
- **Por recorte** se clasifica la postura de un vehículo ya localizado. Se omite la dificultad de encontrarlo en la escena.
- **Por caja** se considera acierto una predicción que coincide con una referencia. La comprobación local usa IoU mínima de 0,50 y una sola coincidencia por referencia. Las cajas sobrantes son falsos positivos.
- **Por evento** habría que asociar vehículo, lugar y tiempo del siniestro. Faltan esas referencias en el conjunto completo.

La precisión es VP/(VP+FP), la sensibilidad es VP/(VP+FN) y F1 es 2VP/(2VP+FP+FN). VP significa verdaderos positivos, FP falsos positivos y FN falsos negativos. Si el denominador es cero se informa como no estimable. IoU divide el área de intersección por el área de unión. mAP50 resume la curva de precisión y sensibilidad a IoU 0,50. mAP50-95 promedia el resultado para umbrales de IoU de 0,50 a 0,95 en incrementos de 0,05.

## E1 · ¿Basta con detectar contacto y frenada?

La primera hipótesis fue que una aproximación seguida de solapamiento y desaceleración permitiría separar accidentes de tráfico ordinario. Se examinaron 51 videos para ajuste y 32 para prueba. Se comprobó el efecto de la huella de contacto y se corrigieron casos de frenada conjunta, frenada tardía y desaparición de un participante.

| Configuración | Videos con accidente marcados | Videos normales marcados | Lectura |
|---|---:|---:|---|
| Regla con umbrales iniciales | 1/16 | 1/16 | Igual frecuencia de señal en ambos grupos |
| Ajuste histórico con caja completa | 2/16 | 2/16 | La mejora en entrenamiento no se mantuvo |
| Modelo temporal a umbral 0,5 | 12/16 | 8/16 | Mayor sensibilidad con más falsas alarmas |

La configuración histórica usó superposición 0,15, velocidad previa 1,5 alturas de caja por segundo, fracción de velocidad posterior 0,25 y contacto de un segundo. Se documentó en el [README](../README.md) antes de los cambios posteriores. El registro `outputs/revision_colisiones.csv` corresponde a la huella inferior de 0,35. La regla permanece desactivada por defecto.

## E2 · ¿Aportan información las trayectorias completas?

`scripts/temporal_accidents.py` muestrea a 5 Hz y calcula desplazamiento, desaceleración, cambio de movimiento, variación de proporciones y área. Requiere continuidad del identificador durante siete muestras. Dos convoluciones temporales producen puntuaciones y se promedian las cinco más altas, que pueden ser discontinuas. Se usaron 60 iteraciones de AdamW, tasa 0,005 y semilla 42.

En `outputs/temporal/test.csv` se registraron 12 VP, 8 FP, 4 FN y 8 negativos correctos. La precisión fue 60 %, la sensibilidad 75 % y F1 66,7 %. La regla inicial obtuvo 50 %, 6,25 % y 11,1 % respectivamente. La comparación reutiliza los mismos 32 videos. Se generaron 97 indicios de cambio de forma en 24 videos de entrenamiento. Son candidatos para revisión. El modelo no determina por sí solo cuándo comenzó un choque.

Para repetir los cálculos desde las trayectorias locales de confianza, elegir un directorio de trabajo que conserve el estado original. El entrenamiento vuelve a escribir los archivos de `outputs/temporal`.

~~~powershell
python -m scripts.sweep_collision outputs/tracks/test --one 0.35,0.15,1.5,0.25,1.0 --review outputs/revision_repetida.csv
python -m scripts.temporal_accidents
~~~

## E3 · ¿Se reconoce la postura del vehículo?

Se extrajeron características de YOLO26n y se ajustó un clasificador lineal regularizado. Cada evaluación excluyó del ajuste el grupo evaluado. Los detalles y los comandos se conservan en [Volcamientos](Volcamientos.md).

| Fase | Aciertos positivos | Controles marcados por error | Interpretación |
|---|---:|---:|---|
| Referencias iniciales | 7/11 | 2/11 | Base sobre 22 recortes elegidos a mano |
| Ampliación con referencias agrupadas | 10/13 | 4/13 | Persisten confusiones de perspectiva |
| Controles adicionales y pesos equilibrados | 10/13 | 8/96 | Incluye 3 errores en 13 controles originales y 5 en los 83 adicionales |

La composición de las muestras cambia. La tercera fila no demuestra por sí misma una mejora en cámaras nuevas. En seis videos de desarrollo se generaron 30 marcas de postura, 24 en una sola grabación. No se confirmó ningún giro con la regla de flujo óptico. La rotación de píxeles puede representar cambios de perspectiva y la pérdida de identidad interrumpe la secuencia. Se decidió localizar directamente el vehículo volcado en cada imagen.

## E4 · ¿Mejora la localización con un detector especializado?

Se entrenó una primera versión YOLO26n en CPU durante 12 épocas con entrada de 320 píxeles. El [inventario de datos](Datos_VTIA.md) detalla la ampliación posterior. El ensayo 01 utilizó GPU Tesla T4 en Colab, Python 3.13.18, PyTorch 2.14.1 con CUDA 13.0 y Ultralytics 8.4.174 según el registro de entrenamiento compartido.

| Ajuste | Accidentes | Vuelcos |
|---|---:|---:|
| Resolución cuadrada | 640 | 640 |
| Lote, semilla y paciencia | 8, 42 y 12 | 8, 42 y 12 |
| Capas iniciales congeladas | 0 | 10 |
| Épocas ejecutadas de 50 | 50 | 18 |
| Época con mayor mAP50-95 registrada en results.csv | 42 | 6 |

El optimizador quedó en modo automático. El entrenamiento de vuelcos paró tras doce épocas sin mejora. Para repetirlo, usar el [notebook](../notebooks/VTIA_Colab.ipynb) con el ZIP verificado en la raíz de Mi unidad, seleccionar GPU y cambiar el nombre del experimento para separar las corridas. Guardar `args.yaml`, `results.csv`, `best.pt`, `last.pt`, las curvas, las matrices y `metricas.json`. Los valores de validación siguientes proceden del registro final de best.pt y pueden diferir de la última fila del CSV.

| Detector y muestra | Precisión | Sensibilidad | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Accidentes, validación | 88,3 % | 86,0 % | 91,7 % | 66,7 % |
| Accidentes, prueba | 90,03 % | 88,70 % | 94,07 % | 69,13 % |
| Vuelcos, validación | 85,0 % | 77,8 % | 78,2 % | 17,6 % |
| Vuelcos, prueba | 92,15 % | 66,67 % | 66,64 % | 41,51 % |

La prueba de accidentes contiene imágenes seleccionadas, muchas posteriores al impacto. La de vuelcos representa solo tres escenas positivas. Las cifras no estiman la probabilidad de detectar un accidente real en una intersección de Boyacá.

### Control de resolución y confianza

Se evaluaron las mismas 21 referencias positivas y siete imágenes de control. La tabla usa un umbral fijo, diferente del punto de operación que resume Ultralytics.

| Pesos | Resolución | Confianza | VP | FP | FN | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Piloto CPU | 320 | 0,05 | 9 | 38 | 12 | 0,265 |
| Ensayo 01 | 320 | 0,086 | 7 | 2 | 14 | 0,467 |
| Ensayo 01 | 640 | 0,086 | 14 | 3 | 7 | 0,737 |
| Ensayo 01 | 640 | 0,50 | 0 | 0 | 21 | 0 |

A umbral 0,086, cambiar solo la resolución de inferencia duplicó los aciertos en esta muestra. Con 640 píxeles, la precisión local a umbral fijo fue 14/17, es decir 82,35 %. El 92,15 % publicado por Colab corresponde a otro punto de la curva. No atribuir el cambio entre el piloto y Colab únicamente a la GPU.

## E5 · ¿Se mantienen los resultados en video continuo?

Se procesaron ocho videos con dos configuraciones, aproximadamente a 4 Hz. Las curvas de validación sugirieron 0,36 para accidentes y 0,086 para vuelcos. Frente al control de 0,50 en ambos modelos, las marcas de accidente pasaron de 11 a 17 y las de vuelco de 0 a 9. Seis marcas de vuelco proceden del mismo video de un camión. Ninguna de las tres muestras de control generó una marca persistente. La duración de esos controles es insuficiente para declarar una tasa de falsas alarmas por hora.

Ver el [desglose por video](Ensayo_01.md) y la [guía de ejecución](Arquitectura_VTIA.md). Las señales repetidas y las detecciones de camiones en circulación impiden usar el recuento como número de accidentes.

## Evidencia y criterios para el próximo ensayo

Los artefactos locales se encuentran bajo `outputs/colab/ensayo_01` y `outputs/incident_review`. Los pesos best.pt verificados tienen las siguientes huellas SHA-256.

| Modelo | SHA-256 |
|---|---|
| accident | `7336a739a5b256cfa49db1fca8893a0267b52d0c3e42baedf90f844c04f5e2b6` |
| rollover | `bb493195f43fd15f42c688c5aab8643baf74cafcd2d28769e98dc09c795b6a55` |

Antes de ajustar de nuevo, separar cámaras e incidentes inéditos. Anotar vehículo, comienzo del impacto o giro, postura final y fin del evento. Incluir tráfico normal prolongado, noche, oclusiones y camiones. Congelar umbrales con validación y medir sensibilidad por evento, falsas alarmas por hora, duplicados por incidente y demora hasta la primera marca correcta. Conservar los resultados negativos y documentar cualquier exclusión. La integración con el panel y el envío automático de emergencias quedan fuera del ensayo 01.

## E6 · Confirmación posterior al ensayo 01

Se añadió una pestaña de revisión humana y se reprodujeron las cajas del ensayo anterior. Ver [método, resultados y omisión en T10](Confirmacion_incidentes.md). La reducción de 26 marcas a cuatro fichas mide carga de revisión. La tasa de falsas alarmas por hora aún se desconoce.


## E7 · ¿Cambia la confirmación al añadir movimiento?

Se conservaron los CSV de los dos modelos visuales y se repitió la confirmación con y sin las trayectorias de los mismos fotogramas. El conjunto abarca los ocho clips de desarrollo y los dos clips adicionales ya vistos en E6. No es una nueva prueba independiente. Las 31 marcas originales se agruparon en cinco avisos por ambas rutas. Solo tres avisos tuvieron una medición vehicular asociada. No se observó una reducción adicional de falsas alarmas ni una recuperación de T10.

La primera versión atribuyó una desaceleración a T12. Los fotogramas mostraron un cambio de encuadre y el paso de camión a automóvil bajo el mismo ID. Tras reiniciar las mediciones ante discontinuidades, el criterio de confirmación fue visual. Ningún evento real de esta muestra activó la vía de frenada o giro seguido de parada. Los casos sintéticos comprueban la lógica, sin establecer sensibilidad en circulación. Evidencia en outputs/motion_review/comparison.csv y [protocolo técnico](Confirmacion_incidentes.md#movimiento-con-bytetrack).


## E8 · Verificación geométrica sintética

El ensayo controlado con dos vehículos a 4 Hz recuperó 36 km/h en 14 estimaciones y 5 m en nueve separaciones. La escena se generó con una proyección de perspectiva conocida. La prueba verifica las fórmulas, sin establecer precisión para una cámara real. Ver [método y validación pendiente](Calibracion_espacial.md).

## E9 · Cinco indicadores de riesgo vial

Ejecutar `python -m scripts.demo_road_risk` con cuatro vehículos, 13 fotogramas a 4 Hz y escala de 10 px/m. Se observó un episodio por indicador. Los extremos fueron TTC de 0,10 s, PET de 0,75 s, desaceleración de 20 m/s², seguimiento de 3 m y exceso de 6 km/h. La parada abrupta es artificial. La prueba de integración está en tests/test_road_risk.py. Véase [Indicadores de riesgo vial](Indicadores_riesgo.md) para reproducir y validar en campo.
 
## E10 · Choque entre motocicleta y automóvil

[Procedimiento, resultados, control y negativos de entrenamiento](E10_impacto_moto.md). El criterio temporal se mide en el video. La ejecución es fuera de línea.

## E11 · Cruce sintético

[Generación y resultados](E11_cruce_sintetico.md). Un choque programado y cero confirmaciones en ambos modos. Este caso se registra como una omisión y se mantiene separado de los videos reales.

## E12 · Marcado automático de incidentes

[Procedimiento, evidencia y pruebas](E12_video_anotado.md). El reproductor marcó retrospectivamente la zona del incidente de E10. Se verificaron la aparición, el cambio de zona y la desaparición del recuadro.
