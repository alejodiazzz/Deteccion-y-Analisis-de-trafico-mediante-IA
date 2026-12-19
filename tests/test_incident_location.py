from app.incident_location import observation, region


def test_confirmation_uses_box_at_confirmation_for_legacy_results():
    e = dict(start=1, confirmed=3, box=[4, 5, 20, 30])
    t, boxes, _ = observation(e, True)
    assert t == 3 and boxes == [e["box"]]
    assert region(boxes, 22, 34) == (0, 0, 21, 33)


def test_rider_uses_separate_approach_and_confirmation_regions():
    e = dict(
        start=1,
        confirmed=3,
        box=[20, 10, 40, 40],
        supporting_box=[5, 20, 15, 35],
        approach_boxes=[[40, 60, 50, 90], [30, 40, 80, 60]],
    )
    t, boxes, _ = observation(e, True)
    assert t == 1 and region(boxes, 100, 100) == (24, 34, 86, 96)
    t, boxes, _ = observation(e, False)
    assert t == 3 and region(boxes, 100, 100) == (0, 4, 46, 46)
