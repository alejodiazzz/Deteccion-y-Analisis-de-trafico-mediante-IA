import csv

import numpy as np

from scripts.rollover import evaluate
from scripts.train_rollover import balanced_fit
from vtia.domain.roll_review import RollReview, image_rotation


def test_paired_video_folds():
    with open("configs/rollover.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        assert row["state"] in {"side", "inverted", "upright"}
        assert 0 <= float(row["fraction"]) < 1
        assert 0 <= int(row["x1"]) < int(row["x2"]) <= 190
        assert 0 <= int(row["y1"]) < int(row["y2"]) <= 120
        assert all(r["fold"] == row["fold"] for r in rows if r["video"] == row["video"])
        pair = [r for r in rows if r["fold"] == row["fold"]]
        assert len(pair) == 2 and sum(r["state"] == "upright" for r in pair) == 1


def test_held_out_labels_do_not_affect_predictions():
    x = np.array([[1.0], [-1.0], [2.0], [-2.0]])
    groups = np.array([1, 1, 2, 2])
    y = np.array([1, -1, 1, -1])
    scores = evaluate(x, y, groups)
    assert np.array_equal(np.sign(scores), y)
    y[:2] *= -1
    assert np.allclose(scores[:2], evaluate(x, y, groups)[:2])


def signals(margins, angles, times=None):
    monitor = RollReview()
    times = times if times is not None else np.arange(len(margins)) / 8
    return [
        event
        for t, m, a in zip(times, margins, angles)
        if (event := monitor.update(t, m, a))
    ]


def test_rotation_requires_prior_upright_and_persistence():
    assert signals([0.4] * 8, [20] * 8) == ["possible_overturned"]
    assert signals([-0.2] * 3 + [0.5] * 4, [0] * 3 + [18, 16, 0, 0]) == [
        "possible_roll_motion"
    ]
    assert signals([-0.2] * 3 + [0.5] * 3, [0] * 3 + [20, -20, 0]) == [
        "possible_overturned"
    ]
    assert signals([-0.2] * 3 + [0.5] * 2, [25] * 5) == []
    assert signals([0.12] * 6, [45] * 6) == []


def test_tracking_gap_resets_evidence():
    assert signals([-0.2] * 3 + [0.5] * 3, [20] * 6, [0, 0.1, 0.2, 1, 1.1, 1.2]) == [
        "possible_overturned"
    ]


def test_flow_measures_rotation_not_translation():
    import cv2

    source = np.random.default_rng(11).integers(0, 256, (120, 120), dtype=np.uint8)
    for angle in (0, 8):
        transform = cv2.getRotationMatrix2D((60, 60), angle, 1)
        transform[:, 2] += (3, 1)
        moved = cv2.warpAffine(source, transform, (120, 120))
        measured = image_rotation(source, moved, (25, 25, 95, 95))
        assert abs(measured + angle) < 2
    assert image_rotation(source * 0, source, (25, 25, 95, 95)) is None


def test_imbalance_does_not_shift_midpoint():
    x = np.array([[-1.0]] * 10 + [[1.0]])
    center, w = balanced_fit(x, x[:, 0])
    assert abs(center[0]) < 1e-6
    assert w[0] > 0
