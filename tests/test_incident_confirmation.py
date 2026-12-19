import csv
import json
import pytest
from vtia.domain.incident_confirmation import Confirmation, Signal
from vtia.application.incident_review import write_incidents


def signal(x=0, task="accident", confidence=0.7):
    return Signal(task, confidence, (x, 0, x + 100, 60))


def play(fn, n=12):
    state = Confirmation(4)
    for i in range(n):
        state.update(i / 4, fn(i))
    return state.events


def test_two_detectors_one_event():
    events = play(lambda _: [signal(), signal(5, "rollover", 0.12), signal()])
    assert len(events) == 1
    assert events[0].confirmed == 1
    assert events[0].evidence == "both"
    assert events[0].last == 2.75


def test_single_requires_sustained_support_and_strength():
    assert play(lambda _: [signal()], 6) == []
    assert play(lambda _: [signal(confidence=0.37)]) == []
    assert play(lambda _: [signal(task="rollover", confidence=0.13)]) == []
    assert play(lambda _: [signal(task="rollover", confidence=0.3)])[0].confirmed == 1.5


def test_moving_vehicle_and_sparse_evidence_rejected():
    assert play(lambda i: [signal(i * 10)]) == []
    assert play(lambda i: [signal()] if i % 3 == 0 else []) == []


def test_occlusion_and_task_change_reuse_event():
    events = play(
        lambda i: [signal()] if i < 8 else [] if i < 18 else [signal(8, "rollover")], 30
    )
    assert len(events) == 1
    assert events[0].segments == 2
    assert events[0].tasks == ["accident", "rollover"]


def test_separate_locations_and_expired_incidents_are_distinct():
    assert len(play(lambda _: [signal(), signal(180)])) == 2
    assert len(play(lambda i: [signal()] if i < 8 or i >= 64 else [], 80)) == 2


def test_time_must_advance():
    session = Confirmation(4)
    session.update(0, [signal()])
    with pytest.raises(ValueError):
        session.update(0, [signal()])


def test_replay_sorts_batched_rows_and_keeps_original(tmp_path):
    path = tmp_path / "input.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("seconds task confidence left top right bottom".split())
        for task in ["accident", "rollover"]:
            for i in reversed(range(6)):
                w.writerow([i / 4, task, 0.5, 0, 0, 20, 20])
    original = path.read_bytes()
    assert len(write_incidents(path, 4, tmp_path)) == 1
    assert path.read_bytes() == original
    assert (
        json.loads((tmp_path / "input.incidents.json").read_text())[0]["evidence"]
        == "both"
    )
