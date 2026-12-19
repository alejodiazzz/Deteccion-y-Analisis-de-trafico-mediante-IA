from vtia.domain.evaluation import iou


class Persistence:
    """Match boxes once per sampled frame and emit one flag per uninterrupted run."""

    def __init__(self):
        self.previous = []

    def update(self, boxes):
        available = self.previous.copy()
        self.previous = []
        for box in boxes:
            best = max(available, key=lambda item: iou(item[0], box), default=None)
            count = 1
            if best and iou(best[0], box) >= 0.3:
                available.remove(best)
                count = best[1] + 1
            self.previous.append((box, count))
        return [count == 3 for _, count in self.previous]
