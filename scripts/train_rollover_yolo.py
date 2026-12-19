"""Train only on train, choose checkpoint on validation."""

from scripts.build_rollover_yolo import BASE, DATA

if __name__ == "__main__":
    from ultralytics import YOLO

    YOLO("yolo26n.pt").train(
        data=str((DATA / "data.yaml").resolve()),
        project=str(BASE.resolve()),
        name="detector",
        epochs=12,
        batch=8,
        imgsz=320,
        device="cpu",
        workers=0,
        freeze=10,
        optimizer="AdamW",
        lr0=0.001,
        warmup_epochs=1,
        seed=42,
        cache=False,
        plots=False,
        mosaic=0.3,
        close_mosaic=3,
        scale=0.25,
        translate=0.08,
        verbose=False,
        amp=False,
    )
