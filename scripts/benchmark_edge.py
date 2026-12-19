"""Edge viability benchmark: PyTorch vs ONNX (FP32 / FP16-weights / INT8-dynamic) on CPU.

Measures per-frame inference latency and FPS on real video frames, plus model size.
Writes outputs/edge_benchmark/results.csv and results.md.

    python scripts/benchmark_edge.py --weights yolo26n.pt --video data/raw/piloto_cruce.mp4 --frames 100
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np


def read_frames(video: Path, n: int):
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {video}")
    return frames


def bench(model, frames, imgsz: int, warmup: int = 5):
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
    times = []
    for f in frames:
        t = time.perf_counter()
        model.predict(f, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
        times.append((time.perf_counter() - t) * 1000)
    return times


def summarize(name: str, path: Path, times: list[float]) -> dict:
    ordered = sorted(times)
    return {
        "variant": name,
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "frames": len(times),
        "mean_ms": round(statistics.mean(times), 1),
        "p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 1),
        "fps": round(1000 / statistics.mean(times), 1),
    }


def make_variants(weights: Path, imgsz: int, out: Path) -> dict[str, Path]:
    from ultralytics import YOLO

    out.mkdir(parents=True, exist_ok=True)
    variants = {"pytorch": weights}
    onnx_path = Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False))
    variants["onnx-fp32"] = onnx_path
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8 = out / f"{weights.stem}-int8.onnx"
        quantize_dynamic(str(onnx_path), str(int8), weight_type=QuantType.QUInt8)
        variants["onnx-int8-dynamic"] = int8
    except Exception as e:  # quantization is best-effort; report and continue
        print(f"INT8 skipped: {e}")
    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16

        fp16 = out / f"{weights.stem}-fp16.onnx"
        onnx.save(convert_float_to_float16(onnx.load(str(onnx_path)), keep_io_types=True), str(fp16))
        variants["onnx-fp16-weights"] = fp16
    except Exception as e:
        print(f"FP16 skipped: {e}")
    return variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--video", default="data/raw/piloto_cruce.mp4")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="outputs/edge_benchmark")
    a = ap.parse_args()

    from ultralytics import YOLO

    out = Path(a.out)
    frames = read_frames(Path(a.video), a.frames)
    rows = []
    for name, path in make_variants(Path(a.weights), a.imgsz, out).items():
        print(f"benchmarking {name} ({path.name}) ...")
        try:
            rows.append(summarize(name, path, bench(YOLO(str(path), task="detect"), frames, a.imgsz)))
        except Exception as e:
            print(f"  {name} failed: {e}")
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| variante | tamaño MB | media ms | p95 ms | FPS |", "|---|---|---|---|---|"]
    lines += [f"| {r['variant']} | {r['size_mb']} | {r['mean_ms']} | {r['p95_ms']} | {r['fps']} |" for r in rows]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"CPU: {__import__('platform').processor()} | frames: {len(frames)} | imgsz: {a.imgsz}")


if __name__ == "__main__":
    main()
