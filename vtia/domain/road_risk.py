"""Offline surrogate safety measures on metric ground tracks, not dispatch signals."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from math import hypot, isfinite, sqrt
import csv
import cv2
import numpy as np

DEFAULTS = {
    "contact_m": 2.0,
    "horizon_s": 6.0,
    "ttc_s": 1.5,
    "pet_s": 1.5,
    "brake_m_s2": 4.0,
    "headway_s": 2.0,
    "limit_kmh": None,
    "lane": None,
    "zone": None,
}
UNITS = {
    "ttc": "s",
    "pet": "s",
    "braking": "m/s2",
    "following": "m",
    "speeding": "km/h",
}


def point(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(type(n) in (int, float) and isfinite(n) for n in value)
    )


def positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def settings(values, plane=None):
    if not isinstance(values, dict) or set(values) - set(DEFAULTS):
        raise ValueError("Configuración de riesgo desconocida.")
    cfg = DEFAULTS | values
    for k, v in cfg.items():
        if (
            k not in ("lane", "zone")
            and not (k == "limit_kmh" and v is None)
            and not positive(v)
        ):
            raise ValueError(f"Valor no válido para {k}")
    if cfg["ttc_s"] > cfg["horizon_s"]:
        raise ValueError("El umbral TTC supera el horizonte de predicción.")
    if plane is not None:
        hull = cv2.convexHull(np.array(plane.config["meters"], dtype=np.float32))

    def inside(p, margin=0):
        return (
            plane is None
            or cv2.pointPolygonTest(hull, tuple(map(float, p)), True) >= margin - 1e-5
        )

    z = cfg["zone"]
    if z is not None and not (
        isinstance(z, dict)
        and point(z.get("center"))
        and positive(z.get("radius_m"))
        and inside(z["center"], z["radius_m"])
    ):
        raise ValueError(
            "La zona circular de conflicto debe quedar dentro de la calibración."
        )
    lane = cfg["lane"]
    if lane is not None and not (
        isinstance(lane, dict)
        and point(lane.get("start"))
        and point(lane.get("end"))
        and positive(lane.get("width_m"))
        and inside(lane["start"])
        and inside(lane["end"])
        and hypot(*sub(lane["end"], lane["start"])) > 0.01
    ):
        raise ValueError(
            "Define el carril con dos puntos distintos dentro de la zona y un ancho positivo."
        )
    return cfg


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def roots(p, v, r):
    a = dot(v, v)
    b = dot(p, v)
    d = b * b - a * (dot(p, p) - r * r)
    if a < 1e-10 or d < 0:
        return None
    return (-b - sqrt(d)) / a, (-b + sqrt(d)) / a


def ttc(p, v, r, horizon):
    """Time until the two reference points first approach within r metres."""
    if dot(p, p) <= r * r:
        return 0.0 if dot(p, v) < 0 else None
    times = roots(p, v, r)
    if times and 0 <= times[0] <= horizon:
        return times[0]
    return None


@dataclass
class State:
    key: tuple
    t: float
    p: tuple
    v: tuple | None
    speed: float | None
    mid: float | None


def crossing(a, b, zone):
    """Interpolate boundary crossings, including a complete transit between frames."""
    times = roots(sub(a.p, zone["center"]), sub(b.p, a.p), zone["radius_m"])
    if not times or times[1] - times[0] < 1e-8:
        return []
    return [
        (a.t + f * (b.t - a.t), kind, a.key)
        for f, kind in zip(times, ("entry", "exit"))
        if 0 < f <= 1
    ]


def following(states, lane):
    delta = sub(lane["end"], lane["start"])
    length = hypot(*delta)
    axis = tuple(c / length for c in delta)
    ordered = []
    for s in states:
        d = sub(s.p, lane["start"])
        longitudinal = dot(d, axis)
        lateral = abs(d[0] * axis[1] - d[1] * axis[0])
        if (
            s.v is None
            or not 0 <= longitudinal <= length
            or lateral > lane["width_m"] / 2
        ):
            continue
        speed = dot(s.v, axis)
        if hypot(*s.v) > 0.3 and speed < 0.866 * hypot(*s.v):
            continue
        ordered.append((longitudinal, speed, s))
    ordered.sort(key=lambda x: x[0])
    for (x, speed, follower), (y, _, leader) in zip(ordered, ordered[1:]):
        if speed > 0.3 and y > x:
            yield follower.key, leader.key, y - x, (y - x) / speed


def evaluate(source, output, cfg, hz):
    cfg = settings(cfg)
    if not positive(hz):
        raise ValueError("Frecuencia inválida")
    w = csv.writer(output)
    w.writerow(
        [
            "seconds",
            "indicator",
            "id_a",
            "segment_a",
            "id_b",
            "segment_b",
            "value",
            "unit",
            "flag",
            "headway_s",
            "episode_start",
        ]
    )
    stats = {
        k: {"samples": 0, "flags": 0, "episodes": 0, "extreme": None} for k in UNITS
    }

    active = {}

    def emit(t, k, a, b, v, flag, headway=None):
        pair = tuple(sorted((a, b))) if k == "ttc" else (a, b)
        key = (k, pair)
        start = flag and (k == "pet" or t - active.get(key, -1e9) > 1.05 / hz)
        if flag:
            active[key] = t
        else:
            active.pop(key, None)
        entry = stats[k]
        entry["episodes"] += int(start)
        entry["samples"] += 1
        entry["flags"] += int(flag)
        op = max if k in ("braking", "speeding") else min
        entry["extreme"] = v if entry["extreme"] is None else op(entry["extreme"], v)
        w.writerow(
            [
                round(t, 4),
                k,
                *a,
                *(b or ("", "")),
                round(v, 4),
                UNITS[k],
                int(flag),
                round(headway, 4) if headway is not None else "",
                int(start),
            ]
        )

    def process(states):
        for a, b in combinations(states, 2):
            if a.v is None or b.v is None:
                continue
            value = ttc(
                sub(a.p, b.p), sub(a.v, b.v), cfg["contact_m"], cfg["horizon_s"]
            )
            if value is not None:
                emit(a.t, "ttc", a.key, b.key, value, value <= cfg["ttc_s"])
        if cfg["lane"]:
            for a, b, d, h in following(states, cfg["lane"]):
                emit(states[0].t, "following", a, b, d, h < cfg["headway_s"], h)

    histories = {}
    transitions = []
    maxgap = 1.05 / hz
    last = -1
    states = []
    for r in csv.DictReader(source):
        t = float(r["seconds"])
        key = (int(r["id"]), int(r["segment"]))
        p = (float(r["x_m"]), float(r["y_m"]))
        if not isfinite(t) or t < last or not point(p):
            raise ValueError("Trayectoria inválida o desordenada.")
        if t != last and states:
            process(states)
            states = []
        last = t
        hist = histories.setdefault(key, deque())
        if hist and t <= hist[-1].t:
            raise ValueError("Muestra repetida.")
        if hist and t - hist[-1].t > maxgap:
            if cfg["zone"]:
                transitions.append((hist[-1].t + maxgap, "lost", key))
            hist.clear()
        while hist and t - hist[0].t > max(3, 3 / hz):
            hist.popleft()
        state = State(key, t, p, None, None, None)
        if cfg["zone"] and not hist:
            if hypot(*sub(p, cfg["zone"]["center"])) < cfg["zone"]["radius_m"]:
                transitions.append((t, "inside", key))
        if hist and cfg["zone"]:
            transitions.extend(crossing(hist[-1], state, cfg["zone"]))
        if hist and r["speed_kmh"] and r["window_s"]:
            dt = float(r["window_s"])
            origin = min(hist, key=lambda s: abs(t - s.t - dt))
            if abs(t - origin.t - dt) < 0.001:
                state.v = tuple(c / dt for c in sub(p, origin.p))
                state.speed = float(r["speed_kmh"]) / 3.6
                state.mid = t - dt / 2
                limit = cfg["limit_kmh"]
                if limit is not None:
                    excess = max(0.0, float(r["speed_kmh"]) - limit)
                    emit(t, "speeding", key, None, excess, excess > 0)
                prev = next(
                    (
                        s
                        for s in reversed(hist)
                        if s.mid is not None and state.mid - s.mid >= 0.4
                    ),
                    None,
                )
                if prev and state.mid - prev.mid <= max(1, 1.1 / hz):
                    decel = max(
                        0.0, (prev.speed - state.speed) / (state.mid - prev.mid)
                    )
                    emit(t, "braking", key, None, decel, decel >= cfg["brake_m_s2"])
        hist.append(state)
        states.append(state)
    if states:
        process(states)
    if cfg["zone"]:
        transitions.extend(
            (h[-1].t + maxgap, "lost", key) for key, h in histories.items() if h
        )
    occupied = set()
    previous = None
    for time, kind, key in sorted(transitions, key=lambda e: (e[0], e[1] != "exit")):
        if kind == "entry":
            if not occupied and previous and previous[1][0] != key[0]:
                pet = time - previous[0]
                emit(time, "pet", previous[1], key, pet, pet <= cfg["pet_s"])
            occupied.add(key)
            previous = None
        elif kind == "inside":
            occupied.add(key)
            previous = None
        elif kind == "exit":
            occupied.discard(key)
            previous = None if occupied else (time, key)
        elif key in occupied:
            occupied.remove(key)
            previous = None
    return stats
