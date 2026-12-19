"""Mark image-space observations without inferring an exact point of impact."""

from pathlib import Path
import subprocess
import tempfile
import shutil

import cv2
import streamlit as st


def observation(event, approach):
    if approach and event.get("approach_boxes"):
        return event["start"], event["approach_boxes"], "Zona de aproximación"
    boxes = [event["box"]]
    if event.get("supporting_box"):
        boxes.append(event["supporting_box"])
    return event["confirmed"], boxes, "Zona de confirmación"


def region(boxes, w, h):
    left, top, right, bottom = zip(*boxes)
    margin = max(6, round(min(w, h) * 0.017))
    return (
        max(0, int(min(left)) - margin),
        max(0, int(min(top)) - margin),
        min(w - 1, int(max(right)) + margin),
        min(h - 1, int(max(bottom)) + margin),
    )


def snapshot(video, t, boxes):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps > 0:
            raise ValueError("No se pudo leer la frecuencia del video.")
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, frame = cap.read()
        if not ok:
            raise ValueError("No se pudo abrir el fotograma seleccionado.")
    finally:
        cap.release()
    h, w = frame.shape[:2]
    bounds = region(boxes, w, h)
    x, y, r, b = bounds
    thickness = max(2, round(min(w, h) / 200))
    cv2.rectangle(frame, (x, y), (r, b), (19, 22, 31), thickness + 2)
    cv2.rectangle(frame, (x, y), (r, b), (0, 203, 255), thickness)
    return frame, bounds


@st.cache_data(show_spinner=False, max_entries=3, ttl=300)
def excerpt(video, mtime, t, bounds):
    x, y, r, b = bounds
    start = max(0, t - 2)
    center = t - start
    effect = (
        f"drawbox=x={x}:y={y}:w={r - x}:h={b - y}:color=0xffcb00:t=4:"
        f"enable='between(t,{max(0, center - 0.25)},{center + 0.65})',"
        "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    )
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "zona.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                str(start),
                "-i",
                str(video),
                "-t",
                "5",
                "-vf",
                effect,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            capture_output=True,
            check=True,
            timeout=40,
        )
        return dest.read_bytes()


def show_location(video, events):
    st.subheader("Ubicación del incidente en el video")
    index = st.selectbox(
        "Incidente para localizar",
        range(len(events)),
        format_func=lambda i: (
            f"Incidente {events[i]['id']} · confirmado a los {events[i]['confirmed']:.2f} s"
        ),
    )
    event = events[index]
    approach = (
        bool(event.get("approach_boxes"))
        and st.radio("Momento", ["Aproximación", "Confirmación"], horizontal=True)
        == "Aproximación"
    )
    t, boxes, label = observation(event, approach)
    st.caption(
        f"{label} · {t:.2f} s. El recuadro amarillo señala la zona observada. El punto exacto del impacto puede variar."
    )
    try:
        frame, bounds = snapshot(video, t, boxes)
    except (ValueError, cv2.error) as exc:
        st.warning(str(exc))
        return
    a, b = st.columns(2)
    name = f"{video.stem}_incidente_{event['id']}_{t:.2f}"
    with a:
        st.image(frame, channels="BGR", width="stretch")
        st.download_button(
            "Descargar fotograma",
            cv2.imencode(".jpg", frame)[1].tobytes(),
            name + ".jpg",
            "image/jpeg",
        )
    with b:
        if shutil.which("ffmpeg"):
            try:
                clip = excerpt(video, video.stat().st_mtime_ns, t, bounds)
                st.video(clip)
                st.download_button(
                    "Descargar clip marcado", clip, name + ".mp4", "video/mp4"
                )
                return
            except (OSError, subprocess.SubprocessError):
                pass
        st.caption("Vista original sin recuadro. No se pudo generar el clip marcado.")
        st.video(str(video), start_time=max(0, int(t - 2)))
