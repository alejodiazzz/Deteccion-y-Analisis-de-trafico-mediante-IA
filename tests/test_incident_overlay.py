import numpy as np
from vtia.adapters.incident_overlay import draw_incidents


def event():
    return dict(
        id=1,
        start=2,
        confirmed=3,
        last=4,
        box=[300, 200, 400, 300],
        evidence="accident",
    )


def frame(t, events, scale=1):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_incidents(img, t, events, scale)
    return img


def test_only_mark_event_interval():
    assert not frame(3, []).any()
    assert not frame(1.99, [event()]).any()
    assert frame(2, [event()]).any()
    assert frame(5, [event()]).any()
    assert not frame(5.01, [event()]).any()


def test_scale_and_concurrent_events():
    other = dict(event(), id=2, box=[40, 80, 100, 140], evidence="rollover")
    img = frame(3, [event(), other], 0.5)
    assert img[:90, :80].any() and img[90:170, 130:230].any()
    assert not img[200:].any()


def test_approach_switches_to_confirmation():
    e = dict(
        event(),
        approach_boxes=[[10, 100, 60, 150], [70, 100, 120, 150]],
        supporting_box=[420, 200, 470, 300],
    )
    assert frame(2.5, [e])[:, :150].any()
    img = frame(3, [e])
    assert not img[:, :150].any()
    assert img[:, 460:].any()
