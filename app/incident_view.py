"""Offline incident review for the selected video. No MQTT client."""

import json
import csv
import io
import pandas as pd
import tempfile
from pathlib import Path

import streamlit as st


def saved_available(root):
    folder = root / "outputs" / "aqm_location"
    return st.get_option("server.address") in ("127.0.0.1", "localhost", "::1") and all(
        (folder / file).is_file()
        for file in ("detalle.jpg", "aproximacion.mp4", "confirmacion.mp4")
    )


def saved_location(root):
    folder = root / "outputs" / "aqm_location"
    st.subheader("Ubicación del incidente en el video")
    st.caption("Grabación guardada · Moto y automóvil · Impacto aproximado a los 13 s")
    left, right = st.columns(2)
    with left:
        st.image(
            str(folder / "detalle.jpg"),
            caption="El recuadro amarillo señala la zona estimada del choque.",
        )
    with right:
        choice = st.radio(
            "Clip marcado", ["Aproximación e impacto", "Confirmación"], horizontal=True
        )
        file = "confirmacion.mp4" if choice == "Confirmación" else "aproximacion.mp4"
        clip = (folder / file).read_bytes()
        st.video(clip)
        st.download_button("Descargar clip marcado", clip, file, "video/mp4")


def render(video, root, auto=False):
    st.subheader("Accidentes y volcamientos")
    st.caption(
        "Revisión local para cámaras fijas. Los avisos requieren verificación humana y no se envían a emergencias."
    )
    if auto:
        st.session_state["risk_demo_enabled"] = False
    demo = st.checkbox("Ver ejemplo sintético de riesgo vial", key="risk_demo_enabled")
    weights = root / "yolo26n.pt"
    use_tracks = (
        st.checkbox(
            "Analizar trayectorias con ByteTrack",
            value=weights.is_file(),
            disabled=demo or not weights.is_file(),
        )
        and weights.is_file()
    )
    enabled = use_tracks and not demo and video is not None
    strict = (
        st.checkbox(
            "Confirmación estricta y análisis de motociclistas (experimental)",
            disabled=not enabled,
            help="Segunda pasada adaptativa. Puede omitir choques sin cambios visibles de movimiento. Los tiempos corresponden al video.",
        )
        and enabled
    )
    if demo:
        st.caption(
            "Desmarca el ejemplo sintético para analizar un video con confirmación estricta."
        )
    elif not weights.is_file():
        st.info(
            "Para activar ByteTrack y la confirmación estricta se necesita yolo26n.pt en la raíz del proyecto."
        )
    elif not use_tracks:
        st.caption("Activa ByteTrack para habilitar la confirmación estricta.")
    if demo:
        from app.ground_view import render_metrics
        from scripts.demo_road_risk import example

        st.info(
            "Simulación de cuatro vehículos. Las medidas y el límite son ficticios."
        )
        plane, tracks = example()
        render_metrics(
            Path("synthetic.mp4"),
            plane,
            tracks,
            dict(fps=4, hz=4, resolution=[640, 480]),
        )
        return
    if video is None:
        st.info("Selecciona o sube un video en la barra lateral.")
        return
    folder = root / "outputs" / "colab" / "ensayo_01"
    if not all(
        (folder / name / "weights" / "best.pt").is_file()
        for name in ("accident", "rollover")
    ):
        st.info(
            "Faltan los pesos de accidente o volcamiento en outputs/colab/ensayo_01."
        )
        return
    from app.ground_view import calibration, render_metrics

    plane = calibration(video) if use_tracks else None
    identity = (
        str(video),
        video.stat().st_mtime_ns,
        video.stat().st_size,
        use_tracks,
        strict,
    )
    if st.button("Revisar incidentes", key="run_incident_review") or auto:
        from vtia.application.incident_review import load_models, review

        st.session_state.pop("incident_result", None)
        try:
            with st.spinner("Analizando el video con los dos detectores…"):
                with tempfile.TemporaryDirectory() as temp:
                    out = Path(temp)
                    report = review(
                        video,
                        load_models(folder, weights if use_tracks else None),
                        out,
                        strict_motion=strict,
                    )
                    raw = (out / (video.stem + ".csv")).read_bytes()
                    grouped = (out / (video.stem + ".incidents.json")).read_bytes()
                    motion = (
                        (out / "motion" / (video.stem + ".csv")).read_bytes()
                        if use_tracks
                        else None
                    )
                    tracks = (
                        (out / "tracks" / (video.stem + ".csv")).read_bytes()
                        if use_tracks
                        else None
                    )
                    marked = None
                    events = json.loads(grouped)
                    if events:
                        from vtia.adapters.incident_overlay import render_incidents

                        dest = out / "marked.mp4"
                        try:
                            render_incidents(video, dest, events)
                            marked = dest.read_bytes()
                        except (OSError, RuntimeError, ValueError) as exc:
                            st.error(f"No se pudo marcar el video completo. {exc}")
                    st.session_state.incident_result = (
                        identity,
                        report,
                        raw,
                        grouped,
                        motion,
                        tracks,
                        marked,
                    )
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"No se completó la revisión. {exc}")
    result = st.session_state.get("incident_result")
    if not result or len(result) != 7 or result[0] != identity:
        return
    _, report, raw, grouped, motion, tracks, marked = result
    events = json.loads(grouped)
    st.subheader("Video analizado")
    if marked:
        st.caption(
            "Los recuadros amarillos señalan zonas estimadas de incidentes confirmados durante la revisión. Video sin audio."
        )
        st.video(marked)
        st.download_button(
            "Descargar video con incidentes",
            marked,
            video.stem + ".incidentes.mp4",
            "video/mp4",
        )
    else:
        st.caption("Video original sin recuadros.")
        st.video(str(video))
    left, right = st.columns(2)
    left.metric("Marcas iniciales", sum(report["review"].values()))
    right.metric("Incidentes para revisar", len(events))
    if strict:
        st.caption(
            f"Modo convencional: {report['baseline_incidents']} incidentes. Segunda pasada: {report['rider_samples']} fotogramas. Una posible caída requiere revisión humana."
        )
    if not events:
        st.warning(
            "Ninguna señal cumplió los criterios de confirmación. Puede haber incidentes breves sin marcar."
        )
    else:
        reason = {
            "rider_impact": "Posible caída de motociclista tras cruce y parada",
            "braking_stop": "Desaceleración y parada",
            "turn_stop": "Giro brusco y parada",
            "both": "Ambos modelos",
            "accident": "Accidente",
            "rollover": "Vehículo volcado",
        }
        st.dataframe(
            [
                {
                    "ID": e["id"],
                    "Inicio (s)": e["start"],
                    "Confirmación (s)": e["confirmed"],
                    "Última señal (s)": e["last"],
                    "Evidencia inicial": reason[e["evidence"]],
                    "ID ByteTrack": (e.get("motion") or {}).get("track_id"),
                    "Tramos agrupados": e["segments"],
                }
                for e in events
            ],
            hide_index=True,
        )

    if events:
        from app.incident_location import show_location

        show_location(video, events)
    if plane is not None and tracks is not None:
        render_metrics(video, plane, tracks, report)
    if motion is not None:
        with st.expander("Velocidad, desaceleración y trayectoria"):
            st.caption(
                "H representa la altura aparente del vehículo. Las medidas describen la imagen y dependen de la perspectiva. Un valor positivo de desaceleración indica pérdida de velocidad."
            )
            df = pd.read_csv(io.BytesIO(motion))
            ids = list(
                dict.fromkeys(
                    [e["motion"]["track_id"] for e in events if e.get("motion")]
                    + df.track_id.tolist()
                )
            )
            if ids:
                selected_id = st.selectbox("Vehículo seguido", ids)
                linked = df[df.track_id == selected_id]
                segment_ids = list(
                    dict.fromkeys(
                        [
                            e["motion"]["segment"]
                            for e in events
                            if e.get("motion")
                            and e["motion"]["track_id"] == selected_id
                        ]
                        + linked.segment.tolist()
                    )
                )
                section = st.selectbox("Tramo continuo", segment_ids)
                data = linked[linked.segment == section].set_index("time")
                import altair as alt
                import ast

                coords = data.box.map(ast.literal_eval)
                path_data = pd.DataFrame(
                    {
                        "t": data.index,
                        "x": [(b[0] + b[2]) / 2 for b in coords],
                        "y": [b[3] for b in coords],
                    }
                )
                st.caption(
                    "Recorrido del centro inferior de la caja en la imagen. El eje vertical crece hacia abajo."
                )
                st.altair_chart(
                    alt.Chart(path_data)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X(
                            "x:Q",
                            title="Posición horizontal (px)",
                            scale=alt.Scale(zero=False),
                        ),
                        y=alt.Y(
                            "y:Q",
                            title="Posición vertical (px)",
                            scale=alt.Scale(reverse=True, zero=False),
                        ),
                        order="t:Q",
                        tooltip=[alt.Tooltip("t:Q", title="Tiempo (s)"), "x:Q", "y:Q"],
                    )
                )

                st.line_chart(
                    data[["speed_h_s"]].rename(columns={"speed_h_s": "Velocidad (H/s)"})
                )
                st.line_chart(
                    data[["deceleration_h_s2"]].rename(
                        columns={"deceleration_h_s2": "Desaceleración (H/s²)"}
                    )
                )
                st.dataframe(
                    data[["speed_px_s", "turn_deg", "braking", "abrupt_turn"]].rename(
                        columns={
                            "speed_px_s": "Velocidad (px/s)",
                            "turn_deg": "Giro (°)",
                            "braking": "Desaceleración brusca",
                            "abrupt_turn": "Giro brusco",
                        }
                    )
                )
            else:
                st.info(
                    "No hay trayectorias continuas suficientes para calcular velocidades."
                )
            st.download_button(
                "Descargar mediciones", motion, video.stem + ".motion.csv", "text/csv"
            )
            st.download_button(
                "Descargar trayectorias", tracks, video.stem + ".tracks.csv", "text/csv"
            )
    marks = [r for r in csv.DictReader(io.StringIO(raw.decode())) if r["review"] == "1"]
    if marks:
        with st.expander("Revisar todas las marcas iniciales"):
            st.dataframe(
                [
                    {
                        "Segundo": float(r["seconds"]),
                        "Modelo": r["task"],
                        "Confianza": float(r["confidence"]),
                    }
                    for r in sorted(marks, key=lambda r: int(r["frame"]))
                ],
                hide_index=True,
            )
    st.download_button(
        "Descargar incidentes",
        grouped,
        video.stem + ".incidents.json",
        "application/json",
    )
    st.download_button(
        "Descargar detecciones originales", raw, video.stem + ".csv", "text/csv"
    )
    return events
