import pytest

from vtia.adapters.yaml_config import dump_point, parse_point
from vtia.domain.alerts import AlertRules
from vtia.domain.behavior import BehaviorMonitor
from vtia.domain.classes import RoadClass as C
from vtia.domain.models import Detection, Line, PointConfig, Weaving, Zone
from vtia.domain.zones import ZoneMonitor

FPS = 10


def square(x0, x1):
    return ((x0, 0), (x1, 0), (x1, 100), (x0, 100))


LANES = (Zone("izq", square(0, 100), lane=True), Zone("centro", square(100, 200), lane=True),
         Zone("der", square(200, 300), lane=True))
LINE = Line("l", (0, 50), (300, 50), "a", "b")


def det(frame, x, track=1, cls=C.MOTORCYCLE, y=90, h=40):
    """A box whose bottom-centre (the anchor) is at (x, y)."""
    return Detection(frame, cls, 0.9, (x - 10, y - h, x + 10, y), track)


def run(monitor, path, **kw):
    """path: x position per frame (None = not seen). Returns the alerts."""
    out = []
    for f, x in enumerate(path):
        if x is not None:
            out += monitor.update(f, [det(f, x, **kw)])
    return out


def weaving_monitor(min_changes=3, window_s=10, classes=frozenset({C.MOTORCYCLE}), zones=LANES):
    cfg = PointConfig((LINE,), zones, weaving=Weaving(classes, min_changes, window_s))
    return BehaviorMonitor(cfg, FPS, lambda t: C.MOTORCYCLE)


def hold(x, n=5):
    return [x] * n  # long enough to count as being in that lane (0.3 s = 3 frames at 10 fps)


def test_zigzag_across_lanes_fires_once_with_the_lane_it_ended_in():
    path = hold(50) + hold(150) + hold(250) + hold(150) + hold(50)  # 4 lane changes
    alerts = run(weaving_monitor(min_changes=3), path)
    assert [a.kind for a in alerts] == ["lane_weaving"]
    assert alerts[0].track_id == 1 and alerts[0].road_class == C.MOTORCYCLE


def test_one_lane_change_is_not_weaving():
    assert run(weaving_monitor(), hold(50) + hold(150)) == []


def test_changes_spread_over_more_than_the_window_do_not_add_up():
    slow = hold(50) + hold(150, 60) + hold(250, 60) + hold(150, 60)  # 3 changes, ~6 s apart
    assert run(weaving_monitor(min_changes=3, window_s=10), slow) == []


def test_brushing_a_lane_edge_for_a_frame_or_two_is_ignored():
    path = hold(50, 10) + [150, 150] + hold(50, 10) + [150] + hold(50, 10) + [250, 250] + hold(50, 10)
    assert run(weaving_monitor(), path) == []


def test_other_classes_are_not_flagged():
    path = hold(50) + hold(150) + hold(250) + hold(150)
    cfg = PointConfig((LINE,), LANES, weaving=Weaving(frozenset({C.MOTORCYCLE}), 3, 10))
    monitor = BehaviorMonitor(cfg, FPS, lambda t: C.CAR)
    assert run(monitor, path, cls=C.CAR) == []


def test_no_weaving_config_means_no_alerts():
    cfg = PointConfig((LINE,), LANES)
    assert run(BehaviorMonitor(cfg, FPS, lambda t: C.MOTORCYCLE), hold(50) + hold(150) + hold(250) + hold(150)) == []


def still_monitor(max_still_s=3, classes=frozenset(), cls=C.CAR):
    zone = Zone("cruce", square(0, 300), max_still_s=max_still_s, still_classes=classes)
    return BehaviorMonitor(PointConfig((LINE,), (zone,)), FPS, lambda t: cls)


def test_object_that_does_not_move_triggers_stationary_after_the_limit():
    alerts = run(still_monitor(3), [100] * 50, cls=C.CAR)
    assert [a.kind for a in alerts] == ["stationary"] and alerts[0].frame == 29  # 30 frames = 3 s


def test_an_object_that_keeps_moving_never_counts_as_still():
    walking = [100 + 4 * i for i in range(50)]  # 4 px/frame: 10 px (0.25 of the 40 px box) is exceeded within 3 frames
    assert run(still_monitor(3), walking) == []


def test_stillness_resets_when_the_object_leaves_the_zone():
    path = [100] * 20 + [500] * 3 + [100] * 20  # 2 s, out, 2 s: never 3 s in one go
    assert run(still_monitor(3), path) == []


def test_still_classes_limit_who_is_flagged():
    path = [100] * 50
    assert run(still_monitor(3, frozenset({C.PEDESTRIAN})), path, cls=C.CAR) == []
    assert len(run(still_monitor(3, frozenset({C.CAR})), path, cls=C.CAR)) == 1


def test_alert_rules_forwards_tracked_detections_to_the_behaviour_rules():
    cfg = PointConfig((LINE,), (Zone("cruce", square(0, 300), max_still_s=1),))
    rules, zones, out = AlertRules(cfg, FPS), ZoneMonitor(cfg.zones, gap_frames=FPS), []
    for f in range(30):
        tracked = [det(f, 100, cls=C.CAR)]
        zones.update(f, tracked)
        out += rules.update(f, [], zones, tracked)
    assert [a.kind for a in out] == ["stationary"]


YAML = {"lines": [{"name": "l", "start": [0, 50], "end": [300, 50], "to_right": "a", "to_left": "b"}],
        "zones": [{"name": "izq", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]], "lane": True},
                  {"name": "der", "polygon": [[100, 0], [200, 0], [200, 100], [100, 100]], "lane": True,
                   "max_still_s": 20, "still_classes": ["car", "bus"]}],
        "weaving": {"classes": ["motorcycle", "bicycle"], "min_changes": 4, "window_s": 8}}


def test_yaml_round_trip_keeps_the_new_fields():
    cfg = parse_point(YAML)
    assert cfg.weaving == Weaving(frozenset({C.MOTORCYCLE, C.BICYCLE}), 4, 8.0)
    assert cfg.zones[1].lane and cfg.zones[1].max_still_s == 20 and cfg.zones[1].still_classes == {C.CAR, C.BUS}
    import yaml
    assert parse_point(yaml.safe_load(dump_point(cfg))) == cfg


def test_weaving_defaults_to_motorcycles_and_needs_two_lanes():
    base = {**YAML, "weaving": {}}
    assert parse_point(base).weaving == Weaving(frozenset({C.MOTORCYCLE}), 3, 10.0)
    one_lane = {**YAML, "zones": [YAML["zones"][0]]}
    with pytest.raises(ValueError, match="two zones"):
        parse_point(one_lane)
    with pytest.raises(ValueError):
        parse_point({**YAML, "weaving": {"min_changes": 1}})


def test_existing_point_files_still_load():
    from pathlib import Path

    from vtia.adapters.yaml_config import load_point
    for f in Path("configs/points").glob("*.yaml"):
        assert load_point(f).weaving is None


def test_point_editor_keeps_lane_stillness_and_weaving_when_saving():
    import sys
    sys.path.insert(0, "app")
    import point_editor
    cfg = parse_point(YAML)
    shapes, attrs = point_editor.shapes_from_point(cfg)
    w = cfg.weaving
    data = point_editor.point_data(shapes, attrs, [], {"classes": sorted(c.value for c in w.classes),
                                                       "min_changes": w.min_changes, "window_s": w.window_s})
    assert parse_point(data) == cfg
