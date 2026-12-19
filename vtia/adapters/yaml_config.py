"""Reads a camera-point YAML (see configs/points/) into a domain PointConfig.

    lines:          # required, at least one
      - {name, start: [x, y], end: [x, y], to_right, to_left, allowed?}
    zones:          # optional
      - {name, polygon: [[x, y], ...], forbidden?: [class, ...], max_dwell_s?, max_occupancy?,
         lane?: true, max_still_s?, still_classes?: [class, ...]}
    restrictions:   # optional
      - {class, hours: ["HH:MM-HH:MM", ...]}
    collision:      # optional, off by default: {min_overlap?: 0.15, min_speed?: 1.5, decel_frac?: 0.25, contact_s?: 1.0}
    weaving:        # optional; needs zones marked `lane: true`
      {classes?: [class, ...] (default motorcycle), min_changes?: 3, window_s?: 10}
"""
from datetime import datetime
from pathlib import Path

import yaml

from vtia.domain.classes import RoadClass
from vtia.domain.models import Collision, Line, PointConfig, Restriction, Weaving, Zone


def load_point(path: Path) -> PointConfig:
    return parse_point(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}, path)


def parse_point(data: dict, path: Path | str = "camera point") -> PointConfig:
    """The same checks as load_point, on data already in memory (e.g. drawn in the dashboard)."""
    try:
        config = PointConfig(
            lines=tuple(_line(item) for item in data["lines"]),
            zones=tuple(_zone(item) for item in data.get("zones") or []),
            restrictions=tuple(_restriction(item) for item in data.get("restrictions") or []),
            weaving=_weaving(data["weaving"]) if data.get("weaving") is not None else None,
            collision=_collision(data["collision"]) if data.get("collision") is not None else None,
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: invalid camera-point config ({e!r}); see the format in {__file__}") from e
    for kind, items in (("line", config.lines), ("zone", config.zones)):
        names = [x.name for x in items]
        if len(set(names)) != len(names):
            raise ValueError(f"{path}: duplicate {kind} names {names}")
    if not config.lines:
        raise ValueError(f"{path}: at least one line is required")
    if config.weaving and sum(z.lane for z in config.zones) < 2:
        raise ValueError(f"{path}: weaving needs at least two zones marked `lane: true`")
    return config


def _line(item: dict) -> Line:
    line = Line(str(item["name"]), _point(item["start"]), _point(item["end"]),
                str(item["to_right"]), str(item["to_left"]), item.get("allowed"))
    if line.allowed is not None and line.allowed not in (line.to_right, line.to_left):
        raise ValueError(f"line {line.name}: allowed must be {line.to_right!r} or {line.to_left!r}")
    return line


def _zone(item: dict) -> Zone:
    polygon = tuple(_point(p) for p in item["polygon"])
    if len(polygon) < 3:
        raise ValueError(f"zone {item['name']}: a polygon needs at least 3 points")
    max_dwell = item.get("max_dwell_s")
    max_occupancy = item.get("max_occupancy")
    max_still = item.get("max_still_s")
    return Zone(str(item["name"]), polygon, frozenset(RoadClass(c) for c in item.get("forbidden") or []),
                None if max_dwell is None else float(max_dwell),
                None if max_occupancy is None else int(max_occupancy),
                bool(item.get("lane", False)), None if max_still is None else float(max_still),
                frozenset(RoadClass(c) for c in item.get("still_classes") or []))


def _weaving(item: dict) -> Weaving:
    weaving = Weaving(frozenset(RoadClass(c) for c in item.get("classes") or [RoadClass.MOTORCYCLE.value]),
                      int(item.get("min_changes", 3)), float(item.get("window_s", 10)))
    if weaving.min_changes < 2 or weaving.window_s <= 0:
        raise ValueError("weaving: min_changes must be at least 2 and window_s positive")
    return weaving


def _collision(item: dict) -> Collision:
    c = Collision(**{k: float(item[k]) for k in ("min_overlap", "min_speed", "decel_frac", "contact_s") if k in item})
    if not 0 < c.min_overlap <= 1 or not 0 <= c.decel_frac < 1 or c.min_speed <= 0 or c.contact_s <= 0:
        raise ValueError("collision: min_overlap in (0, 1], decel_frac in [0, 1), min_speed and contact_s positive")
    return c


def _restriction(item: dict) -> Restriction:
    windows = []
    for span in item["hours"]:
        a, b = (datetime.strptime(t.strip(), "%H:%M").time() for t in str(span).split("-"))
        windows.append((a, b))
    return Restriction(RoadClass(item["class"]), tuple(windows))


def dump_point(config: PointConfig, header: str = "") -> str:
    """YAML text that load_point reads back into `config` (coordinates rounded to whole pixels)."""
    xy = lambda p: [round(p[0]), round(p[1])]  # noqa: E731
    lines = [{"name": ln.name, "start": xy(ln.start), "end": xy(ln.end), "to_right": ln.to_right,
              "to_left": ln.to_left, **({"allowed": ln.allowed} if ln.allowed else {})} for ln in config.lines]
    zones = []
    for z in config.zones:
        item = {"name": z.name, "polygon": [xy(p) for p in z.polygon]}
        if z.forbidden:
            item["forbidden"] = sorted(c.value for c in z.forbidden)
        if z.max_dwell_s is not None:
            item["max_dwell_s"] = z.max_dwell_s
        if z.max_occupancy is not None:
            item["max_occupancy"] = z.max_occupancy
        if z.lane:
            item["lane"] = True
        if z.max_still_s is not None:
            item["max_still_s"] = z.max_still_s
        if z.still_classes:
            item["still_classes"] = sorted(c.value for c in z.still_classes)
        zones.append(item)
    restrictions = [{"class": r.road_class.value, "hours": [f"{a:%H:%M}-{b:%H:%M}" for a, b in r.windows]}
                    for r in config.restrictions]
    weaving = config.weaving and {"classes": sorted(c.value for c in config.weaving.classes),
                                  "min_changes": config.weaving.min_changes, "window_s": config.weaving.window_s}
    collision = config.collision and {"min_overlap": config.collision.min_overlap, "min_speed": config.collision.min_speed,
                                      "decel_frac": config.collision.decel_frac, "contact_s": config.collision.contact_s}
    data = {"lines": lines, **({"zones": zones} if zones else {}),
            **({"restrictions": restrictions} if restrictions else {}), **({"weaving": weaving} if weaving else {}),
            **({"collision": collision} if collision else {})}
    comment = "".join(f"# {row}\n" if row else "#\n" for row in header.splitlines())
    return comment + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, allow_unicode=True)


def _point(value) -> tuple[float, float]:
    x, y = value
    return float(x), float(y)
