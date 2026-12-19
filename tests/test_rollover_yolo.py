from scripts.build_rollover_yolo import label, split
from scripts.eval_rollover_yolo import iou, measure
from scripts.detect_rollover_yolo import Persistence
import pytest


def test_full_frame_label():
    assert label(dict(left=0, top=0, right=570, bottom=360)).split() == [
        "0",
        "0.5000000",
        "0.5000000",
        "1.0000000",
        "1.0000000",
    ]
    with pytest.raises(ValueError):
        label(dict(left=1, top=0, right=572, bottom=360))


def test_group_sizes():
    assert [
        sum(split(i) == p for i in range(1, 14)) for p in ("train", "val", "test")
    ] == [8, 2, 3]


def test_false_detections_and_duplicates():
    a = dict(video="a", positive=1)
    b = dict(video="b", positive=0)
    stats = measure([(a, [(0.7, 0.6), (0.6, 0.8)]), (a, []), (b, [(0.9, 0.0)])], 0.5)
    assert (stats["tp"], stats["fp"], stats["fn"]) == (1, 2, 1)


def test_persistence_matches_once_and_resets():
    p = Persistence()
    box = [1, 2, 5, 6]
    assert iou(box, box) == 1 and iou(box, None) == 0
    assert p.update([box]) == [False]
    assert p.update([box]) == [False]
    assert p.update([box, box]) == [True, False]
    assert p.update([box]) == [False]
    p.update([])
    assert p.update([box]) == [False]
