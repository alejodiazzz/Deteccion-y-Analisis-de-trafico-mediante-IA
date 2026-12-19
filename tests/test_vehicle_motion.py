import pytest
from vtia.domain.vehicle_motion import Kinematics, Motion
from vtia.domain.incident_confirmation import Confirmation, Signal

BOX = (0, 0, 100, 50)


def series(points):
    k = Kinematics(4)
    return [
        k.add(1, "car", n / 4, (x, y, x + 100, y + 50))
        for n, (x, y) in enumerate(points)
    ]


def test_braking_and_units():
    m = series([(0, 0), (25, 0), (50, 0), (50, 0), (50, 0)])[-1]
    assert (m.previous_h_s, m.speed_px_s, m.deceleration_h_s2) == (2, 0, 4)
    assert m.turn_deg is None and m.braking


def test_turn_and_constant_velocity():
    m = series([(0, 0), (25, 0), (50, 0), (50, 25), (50, 50)])[-1]
    assert m.abrupt_turn and m.turn_deg == pytest.approx(90)
    assert m.speed_px_s == 100 and m.deceleration_h_s2 == 0
    assert not series([(x, 0) for x in range(0, 125, 25)])[-1].abrupt_turn


def test_gap_and_different_id():
    k = Kinematics(4)
    for i in range(5):
        k.add(1, "car", i / 4, BOX)
    assert k.add(2, "car", 1.25, BOX) is None
    assert k.add(1, "car", 2, BOX) is None
    with pytest.raises(ValueError):
        k.add(1, "car", 2, BOX)


def run(kind, score=0.38, change=False, other=False, visual=True):
    session = Confirmation(4)
    for i in range(9):
        box = (500, 0, 600, 50) if other else BOX
        fast = kind == "moving"
        motion = Motion(
            2 if change and i >= 2 else 1,
            "car",
            i / 4,
            box,
            50 if fast else 0,
            1 if fast else 0,
            2,
            3,
            80 if kind == "turn" else None,
            kind == "brake" and i == 1,
            kind == "turn" and i == 1,
        )
        session.update(
            i / 4, [Signal("accident", score, BOX)] if visual else [], [motion]
        )
    return session.events


def test_support_only_with_matching_visual_evidence():
    assert not run("brake", visual=False)
    assert not run("brake", other=True)
    assert not run("brake", change=True)
    assert not run("stationary")
    assert run("brake")[0].evidence == "braking_stop"
    assert run("turn")[0].evidence == "turn_stop"
    assert not run("moving", score=0.8)
    assert run("stationary", score=0.8)[0].evidence == "accident"


@pytest.mark.parametrize("vehicle,box", [("truck", BOX), ("car", (0, 0, 220, 50))])
def test_same_id_cannot_bridge_class_or_size_jump(vehicle, box):
    k = Kinematics(4)
    for i in range(5):
        k.add(1, "car", i / 4, BOX)
    assert k.add(1, vehicle, 1.25, box) is None
