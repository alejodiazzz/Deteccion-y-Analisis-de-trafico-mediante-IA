"""Composition root shared by both entry points (cli.py and app/dashboard.py).

Builds the adapters, runs the use cases and writes every output of a video analysis.
"""
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import torch

from vtia.adapters.annotated_video import AnnotatedVideo
from vtia.adapters.anonymized_video import FrameAt, blur_video, contact_sheet
from vtia.adapters.cached_detector import CachedDetector
from vtia.adapters.detection_log import RecordingDetector, log_path, recorded_detections
from vtia.adapters.comparison_files import CACHE_DIR, clear_results, write_comparison
from vtia.adapters.faster_rcnn_detector import FasterRCNNDetector
from vtia.adapters.labels_es import duration
from vtia.adapters.manual_counts import parse_manual_counts
from vtia.adapters.mot_tracker import MotTracker
from vtia.adapters.plate_face_finder import PlateFaceFinder
from vtia.adapters.pdf_report import write_pdf
from vtia.adapters.report_files import write_summary_tables, write_tables
from vtia.adapters.ultralytics_detector import UltralyticsDetector
from vtia.adapters.video_io import video_info
from vtia.adapters.yaml_config import dump_point, load_point
from vtia.adapters.scene_preview import draw_point
from vtia.application.suggest_point import suggest_from_video
from vtia.application.anonymize import regions_per_frame
from vtia.application.compare_models import Comparison, compare_models
from vtia.application.postprocessed import PostProcessed
from vtia.application.process_video import VideoAnalysis, process_video
from vtia.application.summary import Summary, summarize
from vtia.domain.dataset_validation import read_split_manifest
from vtia.domain.models import Alert, PointConfig
from vtia.domain.postprocess import merge_riders, suppress_duplicates
from vtia.domain.timeline import video_start

MODELS = ["yolo26n.pt", "yolo26s.pt", "rtdetr-l.pt", "faster_rcnn"]  # any Ultralytics weights also work
# Tracker threshold per model until calibrated on the project's own data. yolo26n gives low
# confidences: 0.3 counted 9/9 on the sample video and roughly doubled MOTA on VisDrone (2026-10-07).
TRACK_THRESH = {"yolo26n": 0.3}
DEFAULT_TRACK_THRESH = 0.6  # library default


def make_detector(name: str, conf: float):
    return FasterRCNNDetector(conf) if name == "faster_rcnn" else UltralyticsDetector(name, conf)


def default_track_thresh(model: str) -> float:
    return TRACK_THRESH.get(Path(model).stem, DEFAULT_TRACK_THRESH)


def make_tracker(algorithm: str, model: str, track_thresh: float | None = None) -> MotTracker:
    return MotTracker(algorithm, default_track_thresh(model) if track_thresh is None else track_thresh)


def with_postprocess(detector, dedup: float | None = None, riders: float | None = None):
    """Optional clean-up steps (experiments): duplicate removal, then rider merge (E2)."""
    if dedup:
        detector = PostProcessed(detector, lambda f: suppress_duplicates(f, dedup), "dedup")
    if riders:
        detector = PostProcessed(detector, lambda f: merge_riders(f, riders), "riders")
    return detector


def device_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


@dataclass
class Run:
    analysis: VideoAnalysis
    summary: Summary
    out: Path            # folder with every output file
    seconds: float       # processing time
    video: Path | None = None  # the analysed video


def analyze_file(video: Path, point_path: Path, *, model: str = "yolo26n.pt", tracker: str = "bytetrack",
                 track_thresh: float | None = None, conf: float = 0.1, dedup: float | None = None,
                 riders: float | None = None, start: datetime | None = None, out: Path = Path("outputs"), save_video: bool = False,
                 progress: Callable[[int, int], None] | None = None,
                 on_alert: Callable[[Alert, float, datetime | None], None] | None = None, incidents=()) -> Run:
    """Counts, zones and alerts for one video; writes CSVs, report.pdf and optionally annotated.mp4.
    `on_alert(alert, fps, start)` is called as each alert fires (e.g. to publish it)."""
    video = Path(video)
    point = load_point(point_path)
    start = start or video_start(video.stem)
    fps, total_frames = video_info(video)
    out = Path(out) / video.stem
    out.mkdir(parents=True, exist_ok=True)
    if not save_video:
        (out / "annotated.mp4").unlink(missing_ok=True)  # an earlier run's video doesn't match these results
    for f in out.glob(f"*{ANONYMIZED}*"):  # blurred from an earlier run's video: no longer matches
        f.unlink()
    drawer = AnnotatedVideo(video, out / "annotated.mp4", point, incidents) if save_video else None

    def on_frame(i, tracked, crossings, alerts):
        if drawer:
            drawer(i, tracked, crossings, alerts)
        if progress:
            progress(i + 1, total_frames)
        for alert in alerts:
            if on_alert:
                on_alert(alert, fps, start)

    began = time.perf_counter()
    mot = make_tracker(tracker, model, track_thresh)
    try:
        # Replays what anonymizing already detected on the original, when that equals running `model`.
        replay = recorded_detections(video, model, conf, total_frames)
        detector = with_postprocess(replay or make_detector(model, conf), dedup, riders)
        analysis = process_video(video, detector, mot, point, fps, start, on_frame)
    finally:
        if drawer:
            drawer.close()
    seconds = time.perf_counter() - began

    summary = summarize(analysis)
    write_tables(analysis, out)
    write_summary_tables(summary, out)
    write_pdf(out / "report.pdf", summary, analysis, {
        "Video": video.name,
        "Punto de cámara": Path(point_path).name,
        "Inicio": f"{start:%Y-%m-%d %H:%M:%S}" if start else "desconocido",
        "Duración": duration(summary.duration_s),
        "Modelo": f"{Path(model).stem} (confianza mínima {conf})" + (f", dedup {dedup}" if dedup else "")
                  + (f", jinetes unidos ({riders})" if riders else "")
                  + (", detecciones del video original (reutilizadas de la anonimización)" if replay else ""),
        "Tracker": f"{tracker}, umbral {mot.track_thresh}",
        "Procesado en": f"{device_name()}, {analysis.frames / seconds:.1f} cuadros/s",
    })
    return Run(analysis, summary, out, seconds, video)


def watch_source(source, point_path: Path, *, fps: float | None = None, model: str = "yolo26n.pt",
                 tracker: str = "bytetrack", track_thresh: float | None = None, conf: float = 0.1, forwarder=None,
                 realtime: bool = True, max_seconds: float | None = None, telemetry_every: float = 10.0,
                 imgsz: int = 640, stride: int = 1):
    """Runs a stream or file at the source's pace (see application/watch.py). `source` is an RTSP/HTTP url,
    a webcam index or a file path; the frame rate comes from the file, else `fps`, else 25.
    `stride` analyses every stride-th frame; the pipeline then works at fps / stride."""
    from vtia.application.watch import watch
    if fps is None:
        fps = video_info(Path(source))[0] if isinstance(source, (str, Path)) and "://" not in str(source) \
            and Path(source).is_file() else 25.0
    detector = UltralyticsDetector(model, conf, imgsz=imgsz, stride=stride)
    return watch(source, detector, make_tracker(tracker, model, track_thresh), load_point(point_path), fps / stride,
                 forwarder,
                 realtime=realtime, max_seconds=max_seconds, telemetry_every=telemetry_every)


ANONYMIZE_MODEL = "yolo26s.pt"  # recall matters more than speed here: a missed person keeps their face
ANONYMIZE_CONF = 0.1            # low on purpose: blurring a false positive costs nothing; equal to the
                                # analysis default, so the analysis can replay these detections


def anonymize_file(video: Path, out_dir: Path, *, model: str = ANONYMIZE_MODEL, conf: float = ANONYMIZE_CONF,
                   hold_frames: int = 3, refine: bool = True, refresh_every: int = 4,
                   progress: Callable[[int, int], None] | None = None) -> tuple[Path, Path]:
    """Blurs heads, plates and drivers; writes <out_dir>/<name>.mp4 and <name>_check.jpg (frames to
    review by eye). `refine`: plate/face models narrow the blur on near vehicles, searching every
    `refresh_every` frames; without them (or where they find nothing) the fixed bands are used.
    Also writes <name>.detections.jsonl: analyze_file replays it instead of detecting again."""
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{video.stem}.mp4"
    if out.resolve() == video.resolve():
        raise ValueError("the anonymised copy would overwrite the original: choose another output folder")
    return _anonymize(video, video, out, log_path(out), model=model, conf=conf, hold_frames=hold_frames,
                      refine=refine, refresh_every=refresh_every, progress=progress)


ANONYMIZED = "_anonimizado"


def anonymize_run(run: Run, *, progress: Callable[[int, int], None] | None = None) -> tuple[Path, Path]:
    """Blurs the result of an analysis: annotated.mp4 if it was written, else the analysed video.
    Detection runs on the analysed (original) video, never on the annotated one, whose drawn boxes
    and labels would hide people and plates; the regions are scaled to the annotated size.
    Writes <name>_anonimizado.mp4 and its _check.jpg in the run folder."""
    if run.video is None:
        raise ValueError("this run does not record which video was analysed")
    annotated = run.out / "annotated.mp4"
    onto = annotated if annotated.exists() else run.video
    out = run.out / f"{onto.stem}{ANONYMIZED}.mp4"
    # A later yolo26s analysis replays the log. An existing one is kept: it may hold the original's detections.
    log = log_path(run.video)
    return _anonymize(run.video, onto, out, None if log.exists() else log, progress=progress)


def _anonymize(source: Path, onto: Path, out: Path, log: Path | None, *, model: str = ANONYMIZE_MODEL,
               conf: float = ANONYMIZE_CONF, hold_frames: int = 3, refine: bool = True, refresh_every: int = 4,
               progress: Callable[[int, int], None] | None = None) -> tuple[Path, Path]:
    """Finds the private regions on `source` and blurs them on `onto` (same frames, maybe resized)."""
    sheet = out.with_name(f"{out.stem}_check.jpg")
    _, total = video_info(source)
    frame_at = FrameAt(source) if refine else None
    try:
        detector = make_detector(model, conf)
        if log is not None:
            detector = RecordingDetector(detector, log)
        regions = regions_per_frame(source, detector, hold_frames,
                                    finder=PlateFaceFinder() if refine else None, frame_at=frame_at,
                                    refresh_every=refresh_every)
        scale = _width(onto) / _width(source)
        if abs(scale - 1) > 1e-6:
            regions = ([tuple(c * scale for c in b) for b in boxes] for boxes in regions)
        blur_video(onto, out, regions, (lambda i: progress(i, total)) if progress else None)
    finally:
        if frame_at:
            frame_at.close()
    contact_sheet(out, sheet)
    return out, sheet


def _width(video: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
    finally:
        cap.release()


PRELABEL_MODEL = "yolo26x.pt"  # not one of the compared models: keeps the ground truth from leaning toward them


def prelabel_file(video: Path, out_dir: Path, *, model: str = PRELABEL_MODEL, conf: float = 0.25,
                  track_thresh: float = 0.4, keyframe_every: int = 5,
                  progress: Callable[[int, int], None] | None = None) -> tuple[Path, int]:
    """Pre-annotations for CVAT: tracks from a large model, riders merged into their vehicle as the
    annotation guide asks. Returns the MOT 1.1 zip and the number of tracks."""
    from vtia.adapters.cvat_mot import write_preannotations  # only this command needs it

    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps, total = video_info(video)
    detector = with_postprocess(make_detector(model, conf), riders=0.4)
    tracked = []
    for i, frame in enumerate(make_tracker("bytetrack", model, track_thresh).track(detector.detect(video), fps)):
        tracked.append(frame)
        if progress:
            progress(i + 1, total)
    out = out_dir / f"{video.stem}.zip"
    return out, write_preannotations(tracked, out, keyframe_every)


@dataclass
class ComparisonRun:
    comparison: Comparison
    out: Path            # folder with the comparison's files


def compare_file(video: Path, point_path: Path, *, annotations: Path | None = None, manual_csv: str | None = None,
                 models: Sequence[str] = tuple(MODELS), out: Path = Path("outputs/dashboard"),
                 splits: Path = Path("data/splits.csv"),
                 on_model: Callable[[int, int, str], None] | None = None) -> ComparisonRun:
    """Runs every model on one video. Annotations and manual counts are optional; see compare_models."""
    video, splits = Path(video), Path(splits)
    if annotations and splits.is_file() and read_split_manifest(splits).get(video.stem) == "test":
        raise ValueError(f"{video.name} pertenece a la partición de prueba: elegir un modelo con ella invalidaría "
                         "esa evaluación. Usa un clip de validación o compara sin anotaciones.")
    point = load_point(point_path)
    fps, _ = video_info(video)
    truth = map_metric = mot_metric = None
    if annotations:  # only this path needs the evaluation libraries
        from vtia.adapters.coco_map import coco_map as map_metric
        from vtia.adapters.cvat_mot import read_annotations
        from vtia.adapters.trackeval_metrics import mot_metrics as mot_metric
        truth = read_annotations(annotations, video)
    manual = parse_manual_counts(manual_csv, point) if manual_csv else None
    target = Path(out) / video.stem / "comparison"
    clear_results(target)

    def build(model: str):
        return CachedDetector(make_detector(model, 0.01), target / CACHE_DIR), make_tracker("bytetrack", model)

    comparison = compare_models(video, point, fps, models, build, truth=truth, manual=manual,
                                map_metric=map_metric, mot_metric=mot_metric, on_model=on_model)
    write_comparison(target, comparison)
    return ComparisonRun(comparison, target)


SUGGEST_MODEL = ANONYMIZE_MODEL  # the same model: a video anonymized here replays its detections


def suggest_point_file(video: Path, out: Path, *, model: str = SUGGEST_MODEL, seconds: float = 120,
                       conf: float = 0.1, progress: Callable[[int, int], None] | None = None) -> tuple[Path, Path, PointConfig]:
    """Proposes counting lines, carriageway and pedestrian zones from the first `seconds` of the
    video; writes `out` (camera-point YAML) and `out`.png (the proposal over the first frame)."""
    video, out = Path(video), Path(out)
    fps, total = video_info(video)
    limit = min(total, round(fps * seconds)) if total else round(fps * seconds)
    detector = with_postprocess(recorded_detections(video, model, conf, total) or make_detector(model, conf),
                                riders=0.4)  # riders folded into their vehicle: no "pedestrian zone" on the road
    point = suggest_from_video(video, detector, make_tracker("bytetrack", model), fps, seconds,
                               (lambda i: progress(i, limit)) if progress else None)
    if not point.lines:
        raise ValueError(f"no vehicle flow found in the first {seconds:.0f} s of {video.name}: "
                         "try more seconds or draw the lines by hand")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump_point(point, (
        f"Sugerido automáticamente a partir de los primeros {seconds:.0f} s de {video.name} ({Path(model).stem}).\n"
        "Revisar sobre la imagen .png del mismo nombre antes de usarlo: es una propuesta, no una verdad.\n"
        "Las zonas no traen reglas: agregar forbidden, max_dwell_s o max_occupancy donde hagan falta.")),
        encoding="utf-8")
    return out, draw_point(video, point, out.with_suffix(".png")), point
