"""Causal motorcycle conflict hypotheses. Coordinates are pixels, times are video seconds."""

from dataclasses import dataclass
from math import dist


@dataclass(frozen=True)
class Box:
    left: float
    t: float
    r: float
    b: float
    score: float
    cls: int

    @property
    def p(self):
        return ((self.left + self.r) / 2, self.b)

    @property
    def h(self):
        return max(1, self.b - self.t)

    @property
    def aspect(self):
        return (self.r - self.left) / self.h

    @property
    def coords(self):
        return [self.left, self.t, self.r, self.b]


def nearest(box, choices, radius):
    match = min(choices, key=lambda c: dist(box.p, c.p), default=None)
    if match and dist(box.p, match.p) <= radius * box.h:
        return match


@dataclass
class Conflict:
    time: float
    bike: Box
    car: Box
    previous: Box
    stationary: float = 0
    fallen: Box | None = None
    seen: float = 0
    lost_since: float | None = None

    def update(self, t, cars, boxes):
        car = nearest(self.previous, cars, 0.65)
        if not car:
            self.stationary = 0
            return
        if dist(car.p, self.previous.p) > 0.10 * self.car.h:
            self.stationary = 0
        elif not self.stationary:
            self.stationary = t
        self.previous = car
        if any(
            b.cls == 3
            and b.aspect < 0.9
            and b.score >= 0.18
            and dist(b.p, car.p) < car.h
            for b in boxes
        ):
            self.lost_since = None
            return
        if self.lost_since is None:
            self.lost_since = t
        # Require persistent, low-profile evidence after the upright track disappears.
        low = [
            b
            for b in boxes
            if (b.cls == 3 and b.aspect >= 1 or b.cls == 0 and b.aspect >= 1.25)
            and b.h <= 0.85 * self.bike.h
            and dist(b.p, car.p) < 1.8 * self.car.h
        ]
        fallen = nearest(self.fallen, low, 0.6) if self.fallen else None
        if not fallen or t - self.seen > 0.25:
            self.fallen = nearest(car, low, 2)
            self.seen = t
            return
        self.fallen = fallen
        self.seen = t
        if (
            self.stationary
            and t - self.stationary >= 0.35
            and t - self.lost_since >= 0.45
            and dist(car.p, self.car.p) > 0.3 * self.car.h
        ):
            return dict(
                start=self.time,
                approach_boxes=[self.bike.coords, self.car.coords],
                confirmed=t,
                last=t,
                box=car.coords,
                evidence="rider_impact",
                tasks=["accident"],
                peaks={},
                segments=1,
                motion=None,
                supporting_box=fallen.coords,
                supporting_class="person" if fallen.cls == 0 else "motorcycle",
                supporting_score=fallen.score,
                approach_score=self.bike.score,
            )


class RiderImpact:
    def __init__(self):
        self.history = []
        self.pending = []
        self.events = []
        self.burst_until = -1

    def update(self, t, rows):
        boxes = [Box(*r) for r in rows]
        cars = [b for b in boxes if b.cls in (2, 5, 7) and b.score >= 0.4]
        bikes = [b for b in boxes if b.cls == 3 and b.score >= 0.18 and b.aspect < 0.9]
        self.pending = [p for p in self.pending if t - p.time <= 3]
        for p in self.pending[:]:
            event = p.update(t, cars, boxes)
            if event:
                self.pending.remove(p)
                if not any(
                    t - e["confirmed"] < 4 and nearby(e, event) for e in self.events
                ):
                    self.events.append(event)
        self.history = [h for h in self.history if t - h[0] <= 0.65]
        for bike in bikes:
            if cars:
                self.burst_until = max(self.burst_until, t + 1)
            for car in cars:
                if not (
                    car.left <= bike.p[0] <= car.r and abs(bike.b - car.b) < 0.7 * car.h
                ):
                    continue
                if any(dist(p.previous.p, car.p) < car.h for p in self.pending):
                    continue
                for old, bs, cs in self.history:
                    if t - old < 0.3:
                        continue
                    a = nearest(bike, bs, 2.5)
                    b = nearest(car, cs, 1.5)
                    if (
                        a
                        and b
                        and dist(a.p, b.p) - dist(bike.p, car.p) > 0.5 * car.h
                        and dist(a.p, bike.p) > 0.5 * bike.h
                        and dist(b.p, car.p) > 0.2 * car.h
                    ):
                        self.pending.append(Conflict(t, bike, car, car))
                        self.burst_until = max(self.burst_until, t + 3)
                        break
        self.history.append((t, bikes, cars))


def nearby(a, b):
    x, y = [Box(*e["box"], 1, 2) for e in (a, b)]
    return dist(x.p, y.p) < max(x.h, y.h)


def combine(events, riders):
    result = []
    for e in sorted(
        [e for e in events if e["evidence"] != "accident"] + riders,
        key=lambda e: e["confirmed"],
    ):
        duplicate = next(
            (
                p
                for p in result
                if "rider_impact" in (p["evidence"], e["evidence"])
                and e["confirmed"] - p["last"] <= 4
                and nearby(p, e)
            ),
            None,
        )
        if duplicate:
            duplicate["last"] = max(duplicate["last"], e["last"])
            duplicate["tasks"] = sorted(set(duplicate["tasks"] + e["tasks"]))
        else:
            result.append(dict(e, id=len(result) + 1))
    return result
