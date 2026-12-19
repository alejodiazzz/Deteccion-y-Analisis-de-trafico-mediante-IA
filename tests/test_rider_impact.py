from vtia.domain.rider_impact import RiderImpact, combine
import pytest


def car(x):
    return [x - 80, 100, x + 80, 180, 0.8, 2]


def run(kind=3, stop=True, seen=2, stationary=False):
    detector = RiderImpact()
    detector.update(0, [car(200 if stationary else 250), [180, 210, 220, 300, 0.7, 3]])
    detector.update(0.4, [car(200), [180, 130, 220, 200, 0.6, 3]])
    assert detector.burst_until > 0.4
    for i in range(1, 12):
        x = 200 if stationary else 160 if stop else 200 - 15 * i
        rows = [car(x)]
        if 7 <= i < 7 + seen:
            rows.append([x - 105, 140, x - 55, 170, 0.13, kind])
        detector.update(round(0.4 + i * 0.1, 2), rows)
    return detector.events


@pytest.mark.parametrize("kind", [0, 3])
def test_conflict_requires_corroboration(kind):
    events = run(kind)
    assert len(events) == 1
    assert events[0]["confirmed"] == 1.2


def test_no_confirmation_in_normal_traffic():
    assert not run(stop=False)
    assert not run(stationary=True)
    assert not run(seen=1)
    assert not run(seen=0)
    assert not run(kind=2)


def test_strict_keeps_rollover_and_merges_same_location():
    incident = run()[0]
    visual = dict(incident, evidence="accident")
    rollover = dict(
        incident, evidence="rollover", tasks=["rollover"], box=[600, 100, 760, 180]
    )
    braking = dict(incident, evidence="braking_stop", confirmed=1.6, last=2)
    events = combine([visual, rollover, braking], [incident])
    assert [e["id"] for e in events] == [1, 2]
    assert events[1]["last"] == 2
    assert events[0]["tasks"] == ["rollover"]
