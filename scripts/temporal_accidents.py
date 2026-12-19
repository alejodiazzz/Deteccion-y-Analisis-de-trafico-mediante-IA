"""Offline experiment. Run python -m scripts.temporal_accidents from the repository root."""
import csv
import math
from pathlib import Path

import torch
from torch import nn

from scripts.sweep_collision import load
from vtia.domain.classes import RoadClass

VEHICLES = {RoadClass.CAR, RoadClass.BUS, RoadClass.TRUCK}
HZ = 5


def features(video):
    """Sample at 5 Hz. Compare the same track at 0, 0.6 and 1.2 seconds."""
    rows, candidates, history = [], {}, []
    fps = video["fps"]
    for i in range(math.ceil(len(video["frames"]) * HZ / fps)):
        frame = int(i * fps / HZ)
        current = {}
        for d in video["frames"][frame]:
            if d.track_id is None or d.road_class not in VEHICLES:
                continue
            x, y, r, b = d.box
            if min(r-x, b-y) >= 8:
                current[d.track_id] = ((x+r)/2, (y+b)/2, r-x, b-y)
        history.append(current)
        row = [0.] * 5
        if i >= 6:
            for track, end in current.items():
                if any(track not in sample for sample in history[-7:]):
                    continue
                start, mid = history[-7][track], history[-4][track]
                scale = (start[3] + end[3]) / 2
                before = math.dist(start[:2], mid[:2]) / scale
                after = math.dist(mid[:2], end[:2]) / scale
                change = math.hypot(*(a - 2*b + c for a,b,c in zip(start[:2], mid[:2], end[:2]))) / scale
                def aspect(box):
                    return math.log(box[2] / box[3])
                shift = aspect(mid) - aspect(start)
                area = abs(math.log(end[2]*end[3] / (start[2]*start[3])))
                values = [before, max(0., before-after), change, abs(shift), area]
                row = [max(old, min(v, 5.)) for old,v in zip(row, values)]
                # A persistent shape change after motion warrants visual review only.
                if (before > .3 and abs(shift) >= math.log(1.6)
                        and area < math.log(2) and all(
                            (aspect(s[track])-aspect(start))*shift >= .75*shift**2
                            for s in history[-4:])):
                    candidates.setdefault(track, (round(frame/fps, 3), round(math.exp(shift), 2)))
        rows.append(row)
    return torch.tensor(rows).T, candidates


class Temporal(nn.Module):
    """One logit per video, pooling the strongest one-second evidence."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(5, 12, 5, padding=2), nn.ReLU(),
                                 nn.Conv1d(12, 1, 3, padding=1))

    def forward(self, x):
        scores = self.net(x).flatten()
        return scores.topk(min(HZ, scores.numel())).values.mean()


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    out = Path("outputs/temporal")
    out.mkdir(parents=True, exist_ok=True)
    root = Path("outputs/tracks")
    train, test = (load(root / split) for split in ("train", "test"))
    if {v["video"] for v in train} & {v["video"] for v in test}:
        raise ValueError("Video present in both splits")
    model = Temporal()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
    samples = [features(v) for v in train]
    labels = torch.tensor([float(v["label"] == "accident") for v in train])
    for _ in range(60):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            torch.stack([model(x) for x,_ in samples]), labels)
        loss.backward()
        optimizer.step()
    torch.save(model.state_dict(), out / "experimental.pt")
    model.eval()
    with (out / "review.csv").open("w", newline="") as f, torch.no_grad():
        writer = csv.writer(f)
        writer.writerow(["video", "track", "end_s", "aspect_factor", "verified_rollover", "onset_s"])
        for v, (_, candidates) in zip(train, samples):
            for track, (end, factor) in candidates.items():
                writer.writerow([v["video"], track, end, factor, "", ""])
    with (out / "test.csv").open("w", newline="") as f, torch.no_grad():
        writer = csv.writer(f)
        writer.writerow(["video", "label", "score"])
        counts = {"accident": [0,0], "normal": [0,0]}
        for v in test:
            score = model(features(v)[0]).sigmoid().item()
            writer.writerow([v["video"], v["label"], score])
            counts[v["label"]][0] += int(score >= .5)
            counts[v["label"]][1] += 1
        print(counts)


if __name__ == "__main__":
    main()
