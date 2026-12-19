# Indicadores de riesgo vial en VTIA

## Prueba sin cámara

Desde la raíz del proyecto, con el entorno virtual activo, ejecuta `python -m streamlit run app/dashboard.py`. En **Incidentes** marca **Ver ejemplo sintético de riesgo vial**. Cuatro vehículos simulados producen un episodio por indicador. Desmarca la opción para volver al video. Para generar los archivos ejecuta `python -m scripts.demo_road_risk`. El directorio outputs/risk_demo contiene las pistas, el perfil y los resultados. El perfil ficticio solo sirve para esta prueba.

## Configuración de campo

1. Selecciona el video de una cámara fija y activa ByteTrack en Incidentes. Sigue la [calibración espacial](Calibracion_espacial.md) con medidas reales de la calzada. Conserva el encuadre, la resolución y el plano de referencia.
2. Abre **Configurar los cinco indicadores de riesgo**. Introduce el límite aplicable únicamente si lo conoces. Si queda vacío, se omite el exceso.
3. Para seguimiento, dibuja el eje de un carril recto en el sentido de circulación e introduce su ancho medido. Para PET, dibuja del centro del conflicto al borde del círculo. El círculo debe caber en el área calibrada. Sin esas geometrías se omite cada indicador correspondiente.
4. Guarda el YAML, verifica la calibración y procesa el video. Descarga las muestras CSV y el resumen JSON. Usa perfiles separados para otros carriles o cruces. Un cambio de cámara, zoom o encuadre exige recalibrar.

Ejemplo del bloque opcional dentro del YAML de cámara. Las coordenadas están en metros sobre el plano local. Los valores son experimentales. El límite de 30 km/h solo pertenece al ejemplo.

```yaml
risk:
  contact_m: 2
  horizon_s: 6
  ttc_s: 1.5
  pet_s: 1.5
  brake_m_s2: 4
  headway_s: 2
  limit_kmh: 30
  lane: {start: [0, 10], end: [60, 10], width_m: 3.5}
  zone: {center: [40, 25], radius_m: 1}
```

Para repetir el análisis desde consola usa uno de estos comandos. En el segundo, emplea las pistas originales y su frecuencia de análisis real en Hz.

```powershell
python -m vtia.cli review-incidents camara.mp4 --calibration camara.yaml --out outputs/medicion
python -m vtia.cli measure-ground camara.mp4 camara.csv --calibration camara.yaml --hz 4 --out outputs/recalculo
```

## Interpretación y criterios iniciales

Se proyecta el centro inferior de la caja de cada vehículo. Solo se utilizan posiciones dentro de la calibración. La continuidad depende del ID y del tramo de seguimiento. Una pérdida de pista interrumpe las estimaciones. La distinción entre predicción y paso observado sigue los conceptos de [FHWA SSAM](https://www.fhwa.dot.gov/publications/research/safety/08051/02.cfm) y [SUMO SSM](https://sumo.dlr.de/docs/Simulation/Output/SSM_Device.html). La geometría y los umbrales son decisiones de esta implementación.

| Indicador | Cálculo en VTIA | Marca de revisión |
|---|---|---|
| TTC | Primer tiempo en que la separación relativa alcanza 2 m suponiendo velocidades constantes. Se buscan aproximaciones hasta 6 s. Sin encuentro previsto se omite la muestra. | ≤ 1,5 s |
| PET | Tiempo entre la salida de un vehículo y la siguiente entrada de otro tras quedar libre la zona. Se interpolan los cruces del círculo entre muestras. Una ocupación simultánea no equivale a PET cero. | ≤ 1,5 s |
| Posible frenada de emergencia | Caída de rapidez en m/s dividida por el tiempo entre centros de ventanas de velocidad separados al menos 0,4 s. Se acota a cero al acelerar. | ≥ 4 m/s² |
| Distancia de seguimiento | Separación longitudinal en metros frente al siguiente vehículo compatible del carril. Se divide por la velocidad longitudinal del seguidor para obtener el intervalo temporal. Se exige avance superior a 0,3 m/s y se filtran direcciones incompatibles. | Intervalo < 2 s |
| Exceso de velocidad | Diferencia positiva entre rapidez estimada y límite configurado, en km/h. | > 0 km/h |

## Archivos y revisión

- **.risk.csv** contiene seconds, indicator, id_a, segment_a, id_b, segment_b, value y unit. Para seguimiento, A sigue a B y headway_s contiene el intervalo. Para PET, A sale y B entra. Ordena por seconds para reconstruir la cronología.
- **flag** identifica muestras marcadas. **episode_start** vale 1 al comienzo de una serie marcada del mismo indicador y participantes. Una separación superior a 1,05 veces el periodo de muestreo inicia otra serie. Cada PET marcado cuenta por separado. Varios indicadores pueden describir una misma maniobra.
- **.risk.json** conserva settings e indicators. Cada resumen incluye muestras (samples), marcas (flags), episodios (episodes) y extremo (extreme). Se informa el mínimo para TTC, PET y distancia, y el máximo para frenada y exceso. Sin muestras el extremo queda vacío. Revisa configuración y cobertura antes de interpretar un cero.

## Validación pendiente

La prueba sintética comprueba el cálculo. En campo, compara distancias y velocidades con referencias independientes, anota manualmente entradas y salidas y contrasta episodios con video etiquetado por cámara. Registra error absoluto, falsos positivos, omisiones y frecuencia de muestreo. Oclusiones, cambios de ID, curvas, pendientes, vibraciones y cajas imprecisas afectan las medidas. La separación entre puntos estimados difiere del espacio entre parachoques. El TTC simplifica las dimensiones y maniobras futuras. Las ventanas de velocidad pueden suavizar frenadas breves. Los indicadores apoyan la revisión humana y no confirman accidentes, determinan infracciones ni envían alertas automáticas.
