"""Optional ground measurement controls for the incident tab."""

import hashlib
import io

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from vtia.domain.ground_plane import GroundPlane
from vtia.application.ground_metrics import measure


def calibration(video):
    if not st.checkbox(
        "Calibrar la calzada para medir km/h y metros", key=f"metric-{video}"
    ):
        return None
    import point_editor

    EDITOR, frame_image = point_editor.EDITOR, point_editor.frame_image
    from vtia.adapters.video_io import video_info

    token = (
        "geo-"
        + hashlib.sha256(str((video, video.stat().st_mtime_ns)).encode()).hexdigest()[
            :12
        ]
    )
    st.caption(
        "Solo para cámara fija y suelo plano. Usa medidas tomadas sobre el pavimento. Recalibra si cambian la posición, el zoom o el encuadre."
    )
    fps, count = video_info(video)
    frame = st.number_input(
        "Fotograma de referencia",
        min_value=0,
        max_value=max(0, count - 1),
        value=0,
        key=token + "frame",
    )
    image, w, h = frame_image(str(video), frame)
    upload = st.file_uploader(
        "Cargar calibración de esta cámara o crear una debajo",
        type=["yaml", "yml"],
        key=token + "yaml",
    )
    try:
        if upload:
            plane = GroundPlane.load(upload.getvalue().decode("utf-8-sig"), (w, h))
            from vtia.adapters.scene_preview import read_frame

            preview = read_frame(video, frame).copy()
            cv2.polylines(
                preview, [plane.hull.astype(np.int32)], True, (0, 220, 255), 3
            )
            st.image(preview, channels="BGR", caption=plane.config["camera"])
        else:
            st.markdown(
                "Elige **Zona**. Marca las cuatro esquinas de un rectángulo real en orden de perímetro. Pulsa **Cerrar zona**. El primer lado va del punto 1 al 2 y el segundo del 2 al 3."
            )
            shapes = st.session_state.get(token + "shapes", [])
            result = EDITOR(
                key=token,
                data={"image": image, "w": w, "h": h, "shapes": shapes, "labels": {}},
                default={"shapes": shapes},
                on_shapes_change=lambda: None,
            )
            shapes = result.shapes or []
            st.session_state[token + "shapes"] = shapes
            if (
                len(shapes) != 1
                or shapes[0]["kind"] != "zone"
                or len(shapes[0]["pts"]) != 4
            ):
                st.info(
                    "Dibuja una sola zona de cuatro vértices para continuar. Sin ella solo se medirán píxeles."
                )
                return None
            pts = shapes[0]["pts"]
            st.caption(
                " · ".join(
                    f"{i + 1} ({x:.0f}, {y:.0f})" for i, (x, y) in enumerate(pts)
                )
            )
            camera = st.text_input("Cámara y encuadre", video.stem, key=token + "name")
            c1, c2 = st.columns(2)
            a = c1.number_input(
                "Lado 1–2 (m)",
                min_value=0.001,
                value=None,
                format="%.3f",
                key=token + "a",
            )
            b = c2.number_input(
                "Lado 2–3 (m)",
                min_value=0.001,
                value=None,
                format="%.3f",
                key=token + "b",
            )
            if a is None or b is None:
                return None
            plane = GroundPlane.fit(
                dict(
                    camera=camera,
                    resolution=[w, h],
                    pixels=pts,
                    meters=[[0, 0], [a, 0], [a, b], [0, b]],
                ),
                (w, h),
            )
        st.caption(
            "Solo se calculan medidas dentro del perímetro. Verifica una distancia adicional conocida antes de interpretar resultados."
        )
        if len(plane.config["pixels"]) > 4:
            st.caption(
                f"Error cuadrático medio del ajuste en las referencias: {plane.rms_m:.3f} m."
            )
        if st.checkbox("Comprobar una distancia independiente", key=token + "check"):
            from math import dist

            st.write(
                "Dibuja una sola línea entre dos puntos conocidos del pavimento dentro de la zona. Elige puntos distintos de las esquinas de ajuste."
            )
            trial = EDITOR(
                key=token + "line",
                data={"image": image, "w": w, "h": h, "shapes": [], "labels": {}},
                default={"shapes": []},
                on_shapes_change=lambda: None,
            )
            lines = trial.shapes or []
            actual = st.number_input(
                "Longitud medida en campo (m)",
                min_value=0.001,
                value=None,
                format="%.3f",
                key=token + "control",
            )
            if len(lines) == 1 and lines[0]["kind"] == "line" and actual:
                points = [plane.project(*pt) for pt in lines[0]["pts"]]
                if None in points:
                    st.warning(
                        "Ambos extremos deben estar dentro del perímetro calibrado."
                    )
                else:
                    estimated = dist(*points)
                    st.write(
                        f"Longitud estimada {estimated:.3f} m · Error absoluto {abs(estimated - actual):.3f} m · Error relativo {100 * abs(estimated - actual) / actual:.1f} %"
                    )
        from app.risk_view import controls

        controls(
            plane,
            token + hashlib.sha256(plane.dump().encode()).hexdigest()[:12],
            EDITOR,
            image,
            w,
            h,
        )
        st.download_button(
            "Guardar calibración YAML",
            plane.dump().encode(),
            video.stem + ".camera.yaml",
            key=token + "download",
        )
        check = hashlib.sha256(plane.dump().encode()).hexdigest()[:12]
        if st.checkbox(
            "El encuadre coincide y las referencias están medidas en metros",
            key=token + check,
        ):
            return plane
    except ValueError as exc:
        st.error(str(exc))
    return None


@st.cache_data(show_spinner=False, max_entries=3)
def calculate(raw, config, fps, hz):
    plane = GroundPlane.fit(config, config["resolution"])
    pos, pairs = io.StringIO(), io.StringIO()
    stats = measure(io.StringIO(raw.decode()), plane, fps, hz, pos, pairs)
    return stats, pos.getvalue(), pairs.getvalue()


def render_metrics(video, plane, tracks, report):
    if list(report.get("resolution", ())) != plane.config["resolution"]:
        st.warning("Vuelve a analizar este video para verificar su resolución.")
        return
    stats, pos, pairs = calculate(tracks, plane.config, report["fps"], report["hz"])
    from app.risk_view import results

    results(video, plane, pos, report["hz"])
    st.subheader("Mediciones sobre la calzada")
    st.caption(
        f"{stats['inside']} de {stats['observations']} posiciones dentro del área. Distancias entre puntos de apoyo estimados, no entre parachoques."
    )
    if stats["speeds"]:
        df = pd.read_csv(io.StringIO(pos)).dropna(subset=["speed_kmh"])
        choices = list(dict.fromkeys(zip(df.id, df.segment)))
        track, segment = st.selectbox(
            "Velocidad por vehículo y tramo",
            choices,
            format_func=lambda p: f"ID {p[0]} · tramo {p[1]}",
        )
        series = df[(df.id == track) & (df.segment == segment)].set_index("seconds")
        st.line_chart(
            series[["speed_kmh"]].rename(
                columns={"speed_kmh": "Velocidad estimada (km/h)"}
            )
        )
    else:
        st.info(
            "No hay suficientes posiciones consecutivas dentro del área para estimar velocidad."
        )
    if stats["distances"]:
        df = pd.read_csv(io.StringIO(pairs))
        choices = list(dict.fromkeys(zip(df.id_a, df.id_b)))
        a, b = st.selectbox(
            "Distancia entre vehículos",
            choices,
            format_func=lambda p: f"ID {p[0]} e ID {p[1]}",
        )
        series = df[(df.id_a == a) & (df.id_b == b)].set_index("seconds")
        st.line_chart(
            series[["distance_m"]].rename(
                columns={"distance_m": "Separación estimada (m)"}
            )
        )
    else:
        st.info("No coincidieron dos vehículos dentro del área en el mismo fotograma.")
    st.download_button(
        "Descargar posiciones y velocidades",
        pos,
        video.stem + ".ground.csv",
        "text/csv",
    )
    st.download_button(
        "Descargar distancias", pairs, video.stem + ".distances.csv", "text/csv"
    )
