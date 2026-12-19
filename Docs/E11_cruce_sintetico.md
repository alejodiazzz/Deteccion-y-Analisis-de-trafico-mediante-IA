# E11 · Colisión lateral sintética

El archivo outputs/E11/cruce.mp4 contiene una animación original de 8 s a 25 FPS, 1280 × 720 y H.264. La cámara permanece fija. El SUV rojo entra con luz roja y golpea al sedán blanco en el segundo 4 (fotograma 100 contando desde cero). Las trayectorias son programadas y la física es aproximada.

Para repetir el ensayo con FFmpeg y el entorno del proyecto, ejecuta

```powershell
python -m scripts.synthetic_crossing
python -m vtia.cli review-incidents outputs/E11/cruce.mp4 --out outputs/E11/revision --strict-motion
```

El resultado esperado es un choque. Tanto el modo convencional como el estricto omitieron el evento. No hubo cajas de accidente en las 34 muestras convencionales. ByteTrack produjo dos ID de auto en el clip, pero solo uno entre 3,60 y 4,32 s. La segunda pasada analizó 40 fotogramas con reglas especializadas en motos. No hay tiempo de confirmación medible.

Los resultados se encuentran en outputs/E11/revision. Es un caso de diagnóstico con apariencia estilizada. No permite estimar sensibilidad sobre grabaciones reales.
