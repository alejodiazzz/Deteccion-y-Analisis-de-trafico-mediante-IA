"""Experimental review signals only. Angles describe image motion, not 3D roll."""

from collections import deque
from math import atan2, degrees


class RollReview:
    def __init__(self):
        self.samples = deque()
        self.reported = set()

    def update(self, time, margin, angle):
        if self.samples and time - self.samples[-1][0] > 0.45:
            self.samples.clear()
        self.samples.append((time, margin, angle))
        while self.samples[0][0] < time - 2:
            self.samples.popleft()
        recent = list(self.samples)
        if len(recent) < 3:
            return None
        if any(s <= 0.15 for _, s, _ in recent[-3:]):
            return None
        prior = [
            i
            for i in range(2, len(recent) - 3)
            if all(s < 0 for _, s, _ in recent[i - 2 : i + 1])
        ]
        event = "possible_overturned"
        if prior:
            angles = [a for _, _, a in recent[prior[-1] + 1 :]]
            if (
                sum(a is not None for a in angles) >= 2
                and abs(sum(a or 0 for a in angles)) >= 30
            ):
                event = "possible_roll_motion"
        if event in self.reported or "possible_roll_motion" in self.reported:
            return None
        self.reported.add(event)
        return event


def image_rotation(previous, current, box, *, smoothed=False):
    """Robust rotation of matched features inside the previous vehicle box."""
    import cv2
    import numpy as np

    x, y, r, b = box
    # Slight smoothing reduces interpolation noise in the LK residual.
    if not smoothed:
        previous = cv2.GaussianBlur(previous, (5, 5), 1)
        current = cv2.GaussianBlur(current, (5, 5), 1)
    points = cv2.goodFeaturesToTrack(previous[y:b, x:r], 60, 0.02, 4)
    if points is None or len(points) < 6:
        return None
    points += np.array([x, y], dtype=np.float32)
    new, status, err = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    good = (status.ravel() == 1) & (err.ravel() < 25)
    if good.sum() < 6:
        return None
    matrix, mask = cv2.estimateAffinePartial2D(points[good], new[good])
    if matrix is None or mask.sum() < 6 or mask.mean() < 0.6:
        return None
    return degrees(atan2(matrix[1, 0], matrix[0, 0]))
