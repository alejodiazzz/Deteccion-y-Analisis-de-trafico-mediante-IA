import csv
import io
import pytest
from vtia.domain.road_risk import evaluate, settings, ttc
from vtia.application.ground_metrics import measure
from vtia.domain.ground_plane import GroundPlane

PLANE = GroundPlane.fit(
    dict(
        camera="test",
        resolution=[640, 480],
        pixels=[[0, 0], [600, 0], [600, 400], [0, 400]],
        meters=[[0, 0], [60, 0], [60, 40], [0, 40]],
    ),
    (640, 480),
)
CFG = dict(
    limit_kmh=30,
    lane=dict(start=[0, 10], end=[60, 10], width_m=3.5),
    zone=dict(center=[20, 10], radius_m=1),
)


def scenario(paths, options=CFG):
    src = io.StringIO()
    w = csv.writer(src)
    w.writerow("frame seconds id vehicle confidence left top right bottom".split())
    for i in range(max(len(p) for p in paths)):
        for j, path in enumerate(paths, 1):
            if i >= len(path) or path[i] is None:
                continue
            x, y = path[i]
            w.writerow(
                [i, i / 4, j, "car", 0.9, x * 10 - 5, y * 10 - 20, x * 10 + 5, y * 10]
            )
    src.seek(0)
    pos = io.StringIO()
    measure(src, PLANE, 4, 4, pos, io.StringIO())
    pos.seek(0)
    out = io.StringIO()
    stats = evaluate(pos, out, settings(options, PLANE), 4)
    out.seek(0)
    return stats, list(csv.DictReader(out))


def test_ttc_relative_motion():
    assert ttc((12, 0), (-5, 0), 2, 6) == pytest.approx(2)
    assert ttc((12, 0), (5, 0), 2, 6) is None
    assert ttc((12, 0), (0, 0), 2, 6) is None
    assert ttc((12, 3), (-5, 0), 2, 6) is None
    assert ttc((12, 0), (-1, 0), 2, 6) is None
    assert ttc((10, -10), (-5, 5), 2, 6) == pytest.approx(2 - 2 / (50**0.5))


def test_following_leader_nearest_and_speed_limit():
    stats, rows = scenario(
        [
            [(3 + i * 2.5, 10) for i in range(5)],
            [(16, 10)] * 5,
            [(22, 10)] * 5,
            [(15, 14)] * 5,
        ]
    )
    assert stats["speeding"]["extreme"] == pytest.approx(6)
    assert stats["speeding"]["episodes"] == 1
    assert stats["following"]["extreme"] == pytest.approx(3)
    follow = [r for r in rows if r["indicator"] == "following"]
    assert {r["id_b"] for r in follow} == {"2"}
    assert float(follow[-1]["headway_s"]) == pytest.approx(0.3)
    assert stats["ttc"]["extreme"] == pytest.approx(0.1)
    assert stats["following"]["episodes"] == 1


def test_braking_change_and_missing_settings():
    stats, _ = scenario([[(x, 10) for x in [2, 4.5, 7, 7, 7, 7]]], {})
    assert stats["braking"]["extreme"] == pytest.approx(20)
    assert stats["braking"]["episodes"] == 1
    for k in ("speeding", "pet", "following"):
        assert stats[k]["samples"] == 0


def test_crossing_pet_interpolated():
    # Exit at .375 s, entry at 1.125 s.
    stats, rows = scenario(
        [
            [(18 + 2 * i, 10) for i in range(7)],
            [(20, 10 - 10 + 2 * i) for i in range(7)],
        ]
    )
    assert stats["pet"]["extreme"] == pytest.approx(0.75)
    assert stats["pet"]["episodes"] == 1
    assert [r["id_b"] for r in rows if r["indicator"] == "pet"] == ["2"]


def test_crossing_between_frames():
    stats, _ = scenario([[(18, 10), (22, 10)], [(20, 4), (20, 8), (20, 12)]])
    assert stats["pet"]["extreme"] == pytest.approx(0.125)


def test_no_pet_simultaneous_or_unobserved_exit():
    a = [(18, 10), (20, 10), (22, 10)]
    assert scenario([a, a])[0]["pet"]["samples"] == 0
    assert (
        scenario([a[:2], [(20, 4), (20, 6), (20, 8), (20, 10)]])[0]["pet"]["samples"]
        == 0
    )


def test_wrong_way_and_gap():
    stats, _ = scenario(
        [[(5 + i, 10) for i in range(5)], [(20 - i, 10) for i in range(5)]]
    )
    assert stats["following"]["samples"] == 0
    stats, _ = scenario([[(2, 10), (5, 10), (8, 10), None, (9, 10), (9, 10), (9, 10)]])
    assert stats["braking"]["flags"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"limit_kmh": -2},
        {"bad": 1},
        {"ttc_s": 10},
        {"headway_s": float("nan")},
        {"zone": {"center": [1, 1], "radius_m": 4}},
        {"lane": {"start": [2, 2], "end": [2, 2], "width_m": 3}},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        settings(bad, PLANE)


def test_demo_export(tmp_path):
    from scripts.demo_road_risk import main

    risk = main(tmp_path)["risk"]
    assert len(risk) == 5
    assert all(r["episodes"] == 1 for r in risk.values())
    assert risk["pet"]["extreme"] == 0.75
    assert (tmp_path / "synthetic.risk.json").is_file()
