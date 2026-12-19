"""Convert ByteTrack rows to ground coordinates, speeds and same-frame pair distances."""

from collections import deque
import csv
from itertools import combinations, groupby
from math import dist, isfinite
from vtia.domain.vehicle_motion import Kinematics


def measure(source, plane, fps, hz, positions, pairs):
    if not isfinite(fps) or not isfinite(hz) or fps <= 0 or not 0 < hz <= fps + 0.001:
        raise ValueError("Se requiere una frecuencia de video válida.")
    pos = csv.writer(positions)
    gaps = csv.writer(pairs)
    pos.writerow(
        [
            "frame",
            "seconds",
            "id",
            "segment",
            "vehicle",
            "x_m",
            "y_m",
            "speed_kmh",
            "window_s",
        ]
    )
    gaps.writerow(["frame", "seconds", "id_a", "id_b", "distance_m"])
    kine = Kinematics(hz)
    paths = {}
    prev = -1
    total = valid = speeds = distances = 0
    for frame, rows in groupby(
        csv.DictReader(source), key=lambda row: int(row["frame"])
    ):
        if frame <= prev:
            raise ValueError("Los fotogramas deben estar ordenados.")
        prev = frame
        t = frame / fps
        current = {}
        seen = set()
        for row in rows:
            total += 1
            idx = int(row["id"])
            if idx in seen or abs(float(row["seconds"]) - t) > 0.002:
                raise ValueError(
                    "Trayectorias repetidas o tiempos incompatibles con el video."
                )
            seen.add(idx)
            box = tuple(float(row[k]) for k in ("left", "top", "right", "bottom"))
            kine.add(idx, row["vehicle"], t, box)
            segment = kine.segments[idx]
            key = (idx, segment)
            point = plane.project((box[0] + box[2]) / 2, box[3])
            if point is None:
                paths.pop(key, None)
                continue
            valid += 1
            current[idx] = point
            path = paths.setdefault(key, deque())
            path.append((t, point))
            while t - path[0][0] > max(0.8, 2.1 / hz):
                path.popleft()
            speed = duration = ""
            if len(path) >= 3 and t - path[0][0] >= 0.4:
                start, origin = min(list(path)[:-2], key=lambda s: abs(t - s[0] - 0.6))
                dt = t - start
                if dt >= 0.4:
                    duration = round(dt, 4)
                    speed = round(3.6 * dist(point, origin) / dt, 3)
                    speeds += 1
            pos.writerow(
                [
                    frame,
                    round(t, 4),
                    idx,
                    segment,
                    row["vehicle"],
                    round(point[0], 4),
                    round(point[1], 4),
                    speed,
                    duration,
                ]
            )
        for a, b in combinations(sorted(current), 2):
            gaps.writerow(
                [frame, round(t, 4), a, b, round(dist(current[a], current[b]), 4)]
            )
            distances += 1
    return dict(observations=total, inside=valid, speeds=speeds, distances=distances)


def export(tracks, plane, fps, hz, folder):
    from vtia.domain.road_risk import settings, evaluate
    import json

    cfg = settings(plane.config.get("risk", {}), plane)
    folder.mkdir(parents=True, exist_ok=True)
    name = tracks.stem
    with (
        tracks.open(newline="") as src,
        (folder / f"{name}.ground.csv").open("w", newline="") as pos,
        (folder / f"{name}.distances.csv").open("w", newline="") as pairs,
    ):
        stats = measure(src, plane, fps, hz, pos, pairs)
    with (
        (folder / f"{name}.ground.csv").open(newline="") as source,
        (folder / f"{name}.risk.csv").open("w", newline="") as out,
    ):
        stats["risk"] = evaluate(source, out, cfg, hz)
    (folder / f"{name}.risk.json").write_text(
        json.dumps(dict(settings=cfg, indicators=stats["risk"]), indent=2),
        encoding="utf8",
    )
    (folder / f"{name}.camera.yaml").write_text(plane.dump(), encoding="utf8")
    return stats
