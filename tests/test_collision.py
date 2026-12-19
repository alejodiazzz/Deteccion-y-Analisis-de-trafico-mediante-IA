import pytest
import yaml

from vtia.adapters.yaml_config import dump_point, parse_point
from vtia.domain.alerts import AlertRules
from vtia.domain.classes import RoadClass as C
from vtia.domain.collision import CollisionMonitor, overlap
from vtia.domain.edge_events import CHANNEL, LEVEL_CRITICAL, alert_message
from vtia.domain.models import Collision, Detection, Line, PointConfig
from vtia.domain.zones import ZoneMonitor

FPS = 10
W, H = 60, 40


def box(x, y=100, w=W, h=H):
    """Box whose bottom-centre is (x, y)."""
    return (x - w / 2, y - h, x + w / 2, y)


def det(frame, track, x, y=100, cls=C.CAR, w=W, h=H):
    return Detection(frame, cls, 0.9, box(x, y, w, h), track)


def run(scene, params=Collision()):
    """scene: frame -> list of (track, x, y?, cls?) tuples; returns all alerts."""
    monitor, out = CollisionMonitor(params, FPS), []
    for f in range(max(scene) + 1):
        out += monitor.update(f, [det(f, *spec) if len(spec) < 4 else det(f, spec[0], spec[1], spec[2], spec[3])
                                  for spec in scene.get(f, [])])
    return out


def crash(speed=10, impact=30, frames=70, struck_still=True):
    """Car 1 drives right at `speed` px/frame, hits car 2 (parked at x=300) at `impact` and stops dead."""
    scene = {}
    for f in range(frames):
        x1 = 300 - 50 + speed * (f - impact) if f < impact else 250
        x1 = min(x1, 250)
        scene[f] = [(1, x1), (2, 300)]
    return scene


def test_overlap_is_relative_to_the_smaller_box():
    assert overlap(box(0), box(0)) == 1.0
    assert overlap(box(0), box(100)) == 0.0
    assert overlap(box(0, w=100), box(0, w=20)) == 1.0


def test_fast_car_stops_dead_against_another_fires_once_as_critical():
    alerts = run(crash())
    assert [a.kind for a in alerts] == ["collision"] and alerts[0].track_id == 1
    topic, payload = alert_message("tunja", "nodo01", alerts[0], FPS, None)
    assert payload["level"] == LEVEL_CRITICAL and topic == f"tunja/nodo01/{CHANNEL[LEVEL_CRITICAL]}"


def test_two_cars_passing_in_front_of_each_other_is_occlusion_not_collision():
    scene = {f: [(1, 100 + 10 * f, 100), (2, 400 - 10 * f, 110)] for f in range(60)}  # both keep moving
    assert run(scene) == []


def test_car_that_brakes_gradually_behind_a_stopped_one_does_not_fire():
    scene, x, v = {}, 100.0, 10.0
    for f in range(80):
        x, v = x + v, max(v - 0.4, 0.0)  # smooth stop, never abrupt
        scene[f] = [(1, min(x, 245)), (2, 300)]
    assert run(scene) == []


def test_overlap_for_less_than_contact_time_does_not_fire():
    scene = {f: [(1, 100 + 10 * f, 100), (2, 300, 100)] for f in range(25)}
    for f in range(25, 70):
        scene[f] = [(1, 340), (2, 300)] if f < 28 else [(1, 700 + 10 * f), (2, 300)]  # brushes 3 frames, moves on
    assert run(scene) == []


def test_parked_overlapping_boxes_never_fire():
    assert run({f: [(1, 100), (2, 130)] for f in range(80)}) == []


def test_slow_traffic_below_min_speed_does_not_fire():
    assert run(crash(speed=2)) == []  # 0.5 box heights per second


def test_vehicle_hits_pedestrian_and_stops():
    scene = {}
    for f in range(70):
        x1 = min(100 + 10 * f, 250)
        scene[f] = [(1, x1), (2, 300, 100, C.PEDESTRIAN)]
    alerts = run(scene)
    assert len(alerts) == 1 and alerts[0].road_class == C.CAR


def test_untracked_detections_are_ignored():
    monitor = CollisionMonitor(Collision(), FPS)
    d = Detection(0, C.CAR, 0.9, box(100))
    assert monitor.update(0, [d, d]) == []


def test_alert_rules_run_the_monitor_only_when_configured():
    line = Line("l", (0, 50), (600, 50), "a", "b")
    for config, expected in ((PointConfig((line,), collision=Collision()), ["collision"]), (PointConfig((line,)), [])):
        rules, zones, out = AlertRules(config, FPS), ZoneMonitor(config.zones, gap_frames=FPS), []
        for f, specs in crash().items():
            tracked = [det(f, *s) for s in specs]
            zones.update(f, tracked)
            out += [a.kind for a in rules.update(f, [], zones, tracked)]
        assert out == expected


YAML = {"lines": [{"name": "l", "start": [0, 50], "end": [300, 50], "to_right": "a", "to_left": "b"}],
        "collision": {"min_speed": 2.0, "contact_s": 0.4}}


def test_yaml_round_trip_and_defaults():
    cfg = parse_point(YAML)
    assert cfg.collision == Collision(min_speed=2.0, contact_s=0.4)
    assert parse_point(yaml.safe_load(dump_point(cfg))) == cfg
    assert parse_point({**YAML, "collision": {}}).collision == Collision()
    assert parse_point({"lines": YAML["lines"]}).collision is None


@pytest.mark.parametrize("bad", [{"min_overlap": 0}, {"decel_frac": 1}, {"min_speed": 0}, {"contact_s": -1}])
def test_yaml_rejects_nonsense_thresholds(bad):
    with pytest.raises(ValueError):
        parse_point({**YAML, "collision": bad})


def test_upper_bodies_overlapping_in_perspective_without_touching_on_the_ground_do_not_fire():
    scene = {}
    for f in range(70):
        scene[f] = [(1, min(100 + 10 * f, 250), 100), (2, 280, 80)]  # car 2 is behind: boxes overlap, footprints do not
    assert overlap(box(250, 100), box(280, 80)) > 0.15  # the whole boxes do overlap...
    assert run(scene) == []                             # ...but only the ground contact counts


def test_point_editor_keeps_the_collision_settings_when_saving():
    import sys
    sys.path.insert(0, "app")
    import point_editor
    cfg = parse_point(YAML)
    shapes, attrs = point_editor.shapes_from_point(cfg)
    c = cfg.collision
    data = point_editor.point_data(shapes, attrs, [], None, {"min_overlap": c.min_overlap, "min_speed": c.min_speed,
                                                             "decel_frac": c.decel_frac, "contact_s": c.contact_s})
    assert parse_point(data) == cfg

def test_parallel_cars_braking_together_are_not_a_crash():
    scene = {f: [(1, min(f, 20) * 10), (2, min(f, 20) * 10 + (52 if f < 20 else 50))]
             for f in range(45)}
    assert run(scene) == []


def test_late_stop_is_not_attributed_to_old_contact():
    scene = crash()
    for f in range(30, 70):
        shift = min(f - 30, 20) * 10
        scene[f] = [(1, 250 + shift), (2, 300 + shift)]
    assert run(scene) == []


def test_missing_partner_at_confirmation_cannot_trigger():
    scene = crash(frames=41)
    for f in (39, 40):
        scene[f] = scene[f][:1]
    assert run(scene) == []
