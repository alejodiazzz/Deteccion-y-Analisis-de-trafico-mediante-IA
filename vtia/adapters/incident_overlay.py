"""Time-limited, source-coordinate overlays for confirmed incidents only."""

import cv2
from vtia.adapters.video_io import open_writer


def draw_incidents(frame, seconds, events, scale=1.0):
    h, w = frame.shape[:2]
    thickness = max(2, round(min(w, h) / 175))
    font = max(0.45, min(w, h) / 1150)
    for event in events:
        confirmed = event["confirmed"]
        if not event["start"] <= seconds <= max(event["last"], confirmed + 2):
            continue
        if seconds < confirmed and event.get("approach_boxes"):
            boxes = event["approach_boxes"]
        else:
            boxes = [event["box"]]
            if event.get("supporting_box"):
                boxes.append(event["supporting_box"])
        left, top, right, bottom = zip(*boxes)
        pad = 3 * thickness
        x = max(0, round(min(left) * scale) - pad)
        y = max(0, round(min(top) * scale) - pad)
        r = min(w - 1, round(max(right) * scale) + pad)
        b = min(h - 1, round(max(bottom) * scale) + pad)
        if r <= x or b <= y:
            continue
        yellow = (0, 205, 255)
        dark = (18, 23, 32)
        cv2.rectangle(frame, (x, y), (r, b), dark, thickness + 3)
        cv2.rectangle(frame, (x, y), (r, b), yellow, thickness)
        name = "VOLCAMIENTO" if event["evidence"] == "rollover" else "ACCIDENTE"
        label = f"{name} #{event['id']}"
        style = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(label, style, font, 2)
        tx = max(0, min(x, w - tw - 14))
        ty = (
            y - th - base - 10
            if y >= th + base + 10
            else min(b + 3, h - th - base - 10)
        )
        cv2.rectangle(frame, (tx, ty), (tx + tw + 14, ty + th + base + 10), yellow, -1)
        cv2.putText(
            frame, label, (tx + 7, ty + th + 5), style, font, dark, 2, cv2.LINE_AA
        )


def render_incidents(video, destination, events):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, frame = cap.read()
        if not ok or not fps > 0:
            raise ValueError("No se pudo leer el video para marcar los incidentes.")
        writer = open_writer(destination, fps, frame.shape[1::-1])
        try:
            i = 0
            while ok:
                draw_incidents(frame, round(i / fps, 3), events)
                writer.write(frame)
                i += 1
                ok, frame = cap.read()
        finally:
            writer.release()
    finally:
        cap.release()
