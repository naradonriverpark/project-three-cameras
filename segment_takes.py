#!/usr/bin/env python3
"""
Split recorded takes into one clip per sign repetition.

Each take is a single continuous recording of the same sign performed several
times, captured simultaneously from three angles. The three files are frame
aligned by construction (the recorder hands every camera the same start
timestamp), so boundaries are detected once on a single angle and applied to
all three by frame index.

A repetition runs rest -> raise -> sign -> lower -> rest. The cut starts one
second before the hands leave rest and ends shortly after they come back down.

Run:
  python segment_takes.py --detect-only --save-activity
  python segment_takes.py --video some_clip.mp4 --detect-only
  python segment_takes.py --contact-sheet
  python segment_takes.py --from-json --slug vocab_g1_id0276
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import struct
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Imported first on purpose: this re-execs into .venv when needed and is what
# pulls cv2/numpy in, so it has to run before those imports are attempted.
from record_three_webcams import (
    PROJECT_ROOT,
    configured_path,
    sanitize_vocab,
    scan_library,
    signer_folder,
    signer_label,
)

import cv2
import numpy as np

import camera_config as config


# MediaPipe Pose landmark indices.
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16

# mediapipe 1.0 removed mp.solutions, so the Tasks API is the only pose entry
# point. It needs a model bundle, fetched once and cached next to the project.
POSE_MODELS = {0: "pose_landmarker_lite", 1: "pose_landmarker_full", 2: "pose_landmarker_heavy"}
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "{name}/float16/latest/{name}.task"
)

SEGMENT_FIELDS = [
    "slug",
    "vocab_id",
    "word",
    "signer",
    "take",
    "rep",
    "status",
    "cut_start_frame",
    "cut_end_frame",
    "frames",
    "duration_s",
    "left_path",
    "middle_path",
    "right_path",
]


@dataclass
class Segment:
    rep: int
    active_start: int
    active_end: int
    cut_start: int
    cut_end: int
    start_s: float = 0.0
    end_s: float = 0.0

    @property
    def frames(self) -> int:
        return self.cut_end - self.cut_start + 1


@dataclass
class Detection:
    slug: str
    take: int
    fps: float
    total_frames: int
    detect_angle: str
    detect_folder: str
    detector: dict[str, Any]
    baseline: dict[str, float]
    status: str
    name: str = ""
    # None for takes recorded before signers existed.
    signer: int | None = None
    warnings: list[str] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    activity: list[float] | None = None

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["segments"] = [asdict(segment) for segment in self.segments]
        if self.activity is None:
            payload.pop("activity")
        return payload

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Detection:
        data = dict(payload)
        raw_segments = data.pop("segments", [])
        data.pop("activity", None)
        known = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        segments = [
            Segment(**{key: item[key] for key in Segment.__dataclass_fields__ if key in item})
            for item in raw_segments
        ]
        return cls(**known, segments=segments)


# --------------------------------------------------------------------------
# Paths and take selection
# --------------------------------------------------------------------------


def segment_root() -> Path:
    return configured_path(getattr(config, "SEGMENT_ROOT", "segments"))


def segments_csv_path() -> Path:
    return configured_path(getattr(config, "SEGMENT_CSV", "segments.csv"))


def label_to_folder() -> dict[str, str]:
    return {str(camera["label"]): str(camera["folder"]) for camera in config.CAMERAS}


def folder_to_label() -> dict[str, str]:
    return {folder: label for label, folder in label_to_folder().items()}


# Everything a filesystem rejects, plus control characters. Thai and other
# non-ASCII letters are deliberately kept: the point of the output name is that
# a human can read the word without looking the ID up.
INVALID_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_filename(value: str) -> str:
    cleaned = INVALID_FILENAME.sub("", str(value)).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned.strip("._")


def output_name(target: dict[str, Any]) -> str:
    """Human-readable base name: the word first, the VOCAB ID as a tiebreaker.

    Recordings are keyed by slug because sanitize_vocab() drops non-ASCII and
    Thai words reduce to nothing. Output filenames have no such constraint, so
    the word goes back in and the ID only guards against collisions.
    """
    parts = [part for part in (safe_filename(target.get("word", "")),
                               safe_filename(target.get("vocab_id", ""))) if part]
    unique = list(dict.fromkeys(parts))
    return "_".join(unique) or target["slug"]


def signer_part(signer: int | None) -> str:
    """Path fragment identifying the signer, empty for pre-signer recordings."""
    return signer_folder(signer) if signer else ""


def take_json_path(name: str, signer: int | None, take: int) -> Path:
    parts = [part for part in (name, signer_part(signer)) if part]
    return segment_root().joinpath(*parts) / f"take_{take:0{config.TAKE_DIGITS}d}.segments.json"


def segment_output_path(name: str, signer: int | None, folder: str, take: int, rep: int) -> Path:
    digits = config.TAKE_DIGITS
    signer_name = f"{signer_part(signer)}_" if signer else ""
    filename = f"{name}_{signer_name}{folder}_take_{take:0{digits}d}_rep_{rep:02d}{config.VIDEO_EXTENSION}"
    parts = [part for part in (name, signer_part(signer), folder) if part]
    return segment_root().joinpath(*parts) / filename


def take_files(take: dict[str, Any]) -> dict[str, Path]:
    """Map angle folder name -> source video path for one take."""
    return {Path(item["path"]).parent.name: Path(item["path"]) for item in take["files"]}


def select_takes(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Pick which (vocab, take) pairs to process."""
    if args.video:
        source = Path(args.video).expanduser().resolve()
        if not source.is_file():
            raise RuntimeError(f"No such video: {source}")
        slug = sanitize_vocab(args.slug[0]) if args.slug else sanitize_vocab(source.stem)
        signer = int(args.signer[0]) if args.signer else None
        target = {
            "slug": slug or "test_clip",
            "word": args.slug[0] if args.slug else source.stem,
            "vocab_id": source.stem,
            "signer": signer,
            "signer_label": signer_label(signer),
            "take": args.take,
            "files": {source.parent.name: source},
        }
        target["name"] = output_name(target)
        return [target]

    wanted = {sanitize_vocab(slug) for slug in args.slug} if args.slug else None
    signers = {int(value) for value in args.signer} if args.signer else None

    targets: list[dict[str, Any]] = []
    for item in scan_library(include_progress=False):
        slug = item["slug"]
        if wanted is not None and slug not in wanted:
            continue

        # Every take under recordings/ is a valid take: the ones that were not
        # wanted have already been moved to the garbage folder. So all of them
        # are processed, and --signer is the only way to narrow that down.
        for take in item["takes"]:
            if signers is not None and take["signer"] not in signers:
                continue
            if not take.get("complete", True):
                print(f"  skipping {slug} {take['signer_label']} take {take['take']}: "
                      f"only {take['angles']} of {take['expected_angles']} angles")
                continue
            target = {
                "slug": slug,
                "word": item.get("word", slug),
                "vocab_id": item.get("vocab_id", slug),
                "signer": take["signer"],
                "signer_label": take["signer_label"],
                "take": int(take["take"]),
                "files": take_files(take),
            }
            target["name"] = output_name(target)
            targets.append(target)
    return targets


# --------------------------------------------------------------------------
# Signal processing
# --------------------------------------------------------------------------


def interpolate_nans(values: np.ndarray) -> np.ndarray:
    good = ~np.isnan(values)
    if not good.any():
        raise RuntimeError("No usable pose landmarks in this clip.")
    index = np.arange(len(values))
    return np.interp(index, index[good], values[good])


def median_filter(values: np.ndarray, size: int) -> np.ndarray:
    if size <= 1 or len(values) < size:
        return values
    size = size if size % 2 else size + 1
    pad = size // 2
    padded = np.pad(values, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    return np.median(windows, axis=-1)


def moving_average(values: np.ndarray, size: int) -> np.ndarray:
    if size <= 1 or len(values) < size:
        return values
    size = size if size % 2 else size + 1
    pad = size // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(size) / size, mode="valid")


def calibrate(elevation: np.ndarray, high: float, low: float) -> dict[str, float]:
    rest = float(np.percentile(elevation, 20))
    peak = float(np.percentile(elevation, 90))
    span = peak - rest
    return {
        "rest": rest,
        "peak": peak,
        "span": span,
        "t_high": rest + high * span,
        "t_low": rest + low * span,
    }


def hysteresis_runs(values: np.ndarray, t_high: float, t_low: float) -> list[tuple[int, int]]:
    """Runs where the signal rose past t_high, extended back/forward to t_low."""
    runs: list[tuple[int, int]] = []
    active = False
    start = 0
    for index, value in enumerate(values):
        if not active and value >= t_high:
            active = True
            start = index
            while start > 0 and values[start - 1] >= t_low:
                start -= 1
        elif active and value < t_low:
            active = False
            runs.append((start, index - 1))
    if active:
        runs.append((start, len(values) - 1))
    return runs


def merge_runs(runs: list[tuple[int, int]], times: np.ndarray, min_gap: float) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for run in runs:
        if merged and times[run[0]] - times[merged[-1][1]] < min_gap:
            merged[-1] = (merged[-1][0], run[1])
        else:
            merged.append(run)
    return merged


def drop_short(runs: list[tuple[int, int]], times: np.ndarray, min_length: float) -> list[tuple[int, int]]:
    return [run for run in runs if times[run[1]] - times[run[0]] >= min_length]


def resolve_runs(
    runs: list[tuple[int, int]],
    times: np.ndarray,
    expected: int,
    min_gap: float,
    min_sign: float,
    max_gap: float,
) -> tuple[list[tuple[int, int]], list[str]]:
    """Reduce raw runs to `expected` repetitions, widening the merge gap if needed."""
    warnings: list[str] = []
    current = drop_short(merge_runs(runs, times, min_gap), times, min_sign)
    if len(current) == expected:
        return current, warnings

    gap = min_gap
    while len(current) > expected and gap < max_gap:
        gap = min(max_gap, gap * 1.5)
        current = drop_short(merge_runs(runs, times, gap), times, min_sign)
    if len(current) == expected and gap != min_gap:
        warnings.append(f"needed a widened merge gap of {gap:.2f}s to reach {expected} segments")
    return current, warnings


def frame_at(times: np.ndarray, moment: float) -> int:
    return int(np.clip(np.searchsorted(times, moment, side="left"), 0, len(times) - 1))


def pad_runs(
    runs: list[tuple[int, int]],
    times: np.ndarray,
    pre_roll: float,
    tail_pad: float,
) -> list[Segment]:
    """Grow each run by pre-roll/tail in seconds, then keep the cuts disjoint."""
    segments: list[Segment] = []
    previous_end = -1
    for rep, (start, end) in enumerate(runs, start=1):
        cut_start = min(start, frame_at(times, times[start] - pre_roll))
        cut_end = max(end, frame_at(times, times[end] + tail_pad))
        if cut_start <= previous_end:
            cut_start = previous_end + 1
        cut_end = max(cut_end, cut_start)
        segments.append(
            Segment(
                rep=rep,
                active_start=start,
                active_end=end,
                cut_start=cut_start,
                cut_end=cut_end,
                start_s=round(float(times[cut_start]), 3),
                end_s=round(float(times[cut_end]), 3),
            )
        )
        previous_end = cut_end
    return segments


# --------------------------------------------------------------------------
# Pose detection
# --------------------------------------------------------------------------


def pose_model_path(complexity: int) -> Path:
    name = POSE_MODELS[complexity]
    directory = configured_path(getattr(config, "POSE_MODEL_DIR", ".mediapipe_models"))
    path = directory / f"{name}.task"
    if path.exists():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    url = POSE_MODEL_URL.format(name=name)
    print(f"  fetching pose model {name} (one time)...")
    temp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, temp)
    except OSError as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download the pose model from {url}: {exc}") from exc
    temp.replace(path)
    return path


def pose_elevation(video_path: Path, complexity: int, visibility: float) -> dict[str, Any]:
    """Height of the higher wrist above the shoulder line, in shoulder widths.

    The shoulder line is the reference rather than the hips: in a seated,
    upper-body framing the hips are outside the picture and MediaPipe only
    extrapolates them (visibility ~0.03), while the shoulders sit at ~1.0.
    Wrist visibility is deliberately not gated, because the resting pose has
    the hands below the bottom edge and those extrapolated positions are
    exactly the low end of the signal.
    """
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError(
            "mediapipe is required for detection. Install it with:\n"
            "  pip install -r requirements.txt"
        ) from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model_path(complexity))),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    times: list[float] = []
    shoulder_y: list[float] = []
    shoulder_w: list[float] = []
    wrist_y: list[float] = []
    detected = 0
    previous_ms = -1.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            # Source clips can be variable frame rate, so time comes from the
            # container. detect_for_video also demands strictly rising stamps.
            moment = capture.get(cv2.CAP_PROP_POS_MSEC)
            if not moment or moment <= previous_ms:
                moment = previous_ms + 1.0
            previous_ms = moment
            times.append(moment / 1000.0)

            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, int(moment))
            poses = getattr(result, "pose_landmarks", None)
            if not poses:
                shoulder_y.append(np.nan)
                shoulder_w.append(np.nan)
                wrist_y.append(np.nan)
                continue

            detected += 1
            landmark = poses[0]
            left, right = landmark[LEFT_SHOULDER], landmark[RIGHT_SHOULDER]
            if min(left.visibility, right.visibility) >= visibility:
                shoulder_y.append((left.y + right.y) / 2.0)
                shoulder_w.append(abs(left.x - right.x))
            else:
                shoulder_y.append(np.nan)
                shoulder_w.append(np.nan)
            wrist_y.append(min(landmark[LEFT_WRIST].y, landmark[RIGHT_WRIST].y))
    finally:
        landmarker.close()
        capture.release()

    total = len(wrist_y)
    if total == 0:
        raise RuntimeError(f"No frames decoded from {video_path}")

    shoulder_array = np.array(shoulder_y, dtype=float)
    width_array = np.array(shoulder_w, dtype=float)
    if np.isnan(shoulder_array).all():
        raise RuntimeError("Never located the shoulders; check the detection angle.")

    shoulder_ref = float(np.nanmedian(shoulder_array))
    width_ref = float(np.nanmedian(width_array))
    if width_ref <= 1e-6:
        raise RuntimeError("Shoulder width reference is degenerate; check the detection angle.")

    elevation = (shoulder_ref - interpolate_nans(np.array(wrist_y, dtype=float))) / width_ref
    times_array = np.array(times, dtype=float)
    duration = float(times_array[-1] - times_array[0]) or 1e-6
    return {
        "elevation": elevation,
        "times": times_array,
        "fps": (total - 1) / duration if total > 1 else 30.0,
        "total_frames": total,
        "detected_frames": detected,
        "shoulder_width": width_ref,
    }


def detect_take(target: dict[str, Any], args: argparse.Namespace) -> Detection:
    labels = folder_to_label()
    available = list(target["files"])
    if args.detect_angle == "auto":
        candidates = available
    else:
        preferred = label_to_folder().get(args.detect_angle)
        candidates = [preferred] if preferred in target["files"] else available

    best: dict[str, Any] | None = None
    failures: list[str] = []
    for folder in candidates:
        try:
            measured = pose_elevation(target["files"][folder], args.model_complexity, args.visibility)
        except RuntimeError as exc:
            failures.append(f"{folder}: {exc}")
            continue
        smoothed = moving_average(median_filter(measured["elevation"], args.median), args.smooth)
        baseline = calibrate(smoothed, args.high, args.low)
        score = baseline["span"] * (measured["detected_frames"] / max(1, measured["total_frames"]))
        if best is None or score > best["score"]:
            best = {
                **measured,
                "folder": folder,
                "angle": labels.get(folder, folder),
                "smoothed": smoothed,
                "baseline": baseline,
                "score": score,
            }

    if best is None:
        raise RuntimeError("Pose detection failed on every angle. " + "; ".join(failures))

    times = best["times"]
    total = best["total_frames"]
    baseline = best["baseline"]
    warnings: list[str] = []

    if best["detected_frames"] < total * 0.8:
        warnings.append(f"pose found in only {best['detected_frames']}/{total} frames on {best['angle']}")

    runs = hysteresis_runs(best["smoothed"], baseline["t_high"], baseline["t_low"])
    runs, resolve_warnings = resolve_runs(
        runs, times, args.reps, args.min_gap, args.min_sign, args.max_gap
    )
    warnings.extend(resolve_warnings)

    status = "ok"
    if baseline["span"] < args.min_span:
        status = "needs_manual"
        warnings.append(
            f"activity range {baseline['span']:.3f} shoulder-widths is below --min-span "
            f"{args.min_span}; the hands may never leave rest"
        )
    if len(runs) != args.reps:
        status = "needs_manual"
        warnings.append(f"found {len(runs)} repetitions, expected {args.reps}")

    detection = Detection(
        slug=target["slug"],
        name=target["name"],
        signer=target["signer"],
        take=target["take"],
        fps=round(best["fps"], 4),
        total_frames=total,
        detect_angle=best["angle"],
        detect_folder=best["folder"],
        detector={
            "method": "mediapipe_tasks_pose",
            "reference": "shoulder_line / shoulder_width",
            "model": POSE_MODELS[args.model_complexity],
            "visibility": args.visibility,
            "median": args.median,
            "smooth": args.smooth,
            "high": args.high,
            "low": args.low,
            "min_sign_s": args.min_sign,
            "min_gap_s": args.min_gap,
            "pre_roll_s": args.pre_roll,
            "tail_pad_s": args.tail_pad,
            "detected_frames": best["detected_frames"],
            "shoulder_width": round(best["shoulder_width"], 5),
        },
        baseline={key: round(value, 5) for key, value in baseline.items()},
        status=status,
        warnings=warnings,
        segments=pad_runs(runs, times, args.pre_roll, args.tail_pad),
    )
    if args.save_activity:
        detection.activity = [round(float(value), 5) for value in best["smoothed"]]
    return detection


# --------------------------------------------------------------------------
# Cutting
# --------------------------------------------------------------------------


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError(
            "ffmpeg is not on PATH. Install it (Linux: apt install ffmpeg, "
            "Windows: winget install Gyan.FFmpeg) and reopen the shell."
        )
    return path


def cut_command(source: Path, destination: Path, segment: Segment, fps: float, crf: int) -> list[str]:
    # Selecting by frame number rather than timestamp is what guarantees every
    # angle receives exactly the same frames.
    select = f"select=between(n\\,{segment.cut_start}\\,{segment.cut_end}),setpts=N/FRAME_RATE/TB"
    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(source),
        "-vf", select,
        "-an",
        "-r", f"{fps:.6f}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(destination),
    ]


def cut_take(target: dict[str, Any], detection: Detection, args: argparse.Namespace) -> list[Path]:
    jobs: list[tuple[Path, Path, Segment]] = []
    for folder, source in sorted(target["files"].items()):
        for segment in detection.segments:
            destination = segment_output_path(target["name"], detection.signer, folder, detection.take, segment.rep)
            if destination.exists() and not args.force:
                continue
            jobs.append((source, destination, segment))

    if args.dry_run:
        for source, destination, segment in jobs:
            print(f"      would cut frames {segment.cut_start}-{segment.cut_end} -> {destination}")
        return []

    if not jobs:
        return []
    require_ffmpeg()

    def run(job: tuple[Path, Path, Segment]) -> Path:
        source, destination, segment = job
        destination.parent.mkdir(parents=True, exist_ok=True)
        command = cut_command(source, destination, segment, detection.fps, args.crf)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {destination.name}: {result.stderr.strip()}")
        return destination

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        return list(pool.map(run, jobs))


def verify_take(detection: Detection, target: dict[str, Any]) -> list[str]:
    """Every angle of a repetition must end up with the same frame count."""
    problems: list[str] = []
    for segment in detection.segments:
        counts: dict[str, int | None] = {}
        for folder in target["files"]:
            path = segment_output_path(target["name"], detection.signer, folder, detection.take, segment.rep)
            counts[folder] = video_frame_count(path) if path.exists() else None
        present = {folder: value for folder, value in counts.items() if value is not None}
        if len(present) != len(counts):
            missing = sorted(set(counts) - set(present))
            problems.append(f"rep {segment.rep}: missing output for {', '.join(missing)}")
            continue
        unique = set(present.values())
        if len(unique) != 1:
            problems.append(f"rep {segment.rep}: frame counts differ across angles {present}")
        elif unique.pop() != segment.frames:
            problems.append(
                f"rep {segment.rep}: expected {segment.frames} frames, got {list(present.values())[0]}"
            )
    return problems


def video_frame_count(path: Path) -> int | None:
    """Sample count of the video track. Exact, and needs no decoder.

    Walks each trak and only counts the one whose hdlr is 'vide' -- summing
    every stts in the file would fold in the audio track's sample count.
    """
    try:
        data = path.read_bytes()
    except OSError:
        return None

    containers = {b"moov", b"mdia", b"minf", b"stbl"}

    def children(start: int, end: int) -> list[tuple[bytes, int, int]]:
        found = []
        position = start
        while position + 8 <= end:
            size = struct.unpack(">I", data[position:position + 4])[0]
            kind = data[position + 4:position + 8]
            body = position + 8
            if size == 1:
                size = struct.unpack(">Q", data[position + 8:position + 16])[0]
                body = position + 16
            elif size == 0:
                size = end - position
            if size < 8:
                break
            found.append((kind, body, position + size))
            position += size
        return found

    def find_traks(start: int, end: int, out: list[tuple[int, int]]) -> None:
        for kind, body, stop in children(start, end):
            if kind == b"trak":
                out.append((body, stop))
            elif kind == b"moov":
                find_traks(body, stop, out)

    def descend(start: int, end: int, target: bytes) -> tuple[int, int] | None:
        for kind, body, stop in children(start, end):
            if kind == target:
                return body, stop
            if kind in containers:
                found = descend(body, stop, target)
                if found is not None:
                    return found
        return None

    traks: list[tuple[int, int]] = []
    find_traks(0, len(data), traks)
    for body, stop in traks:
        handler = descend(body, stop, b"hdlr")
        if handler is None or data[handler[0] + 8:handler[0] + 12] != b"vide":
            continue
        stts = descend(body, stop, b"stts")
        if stts is None:
            continue
        entries = struct.unpack(">I", data[stts[0] + 4:stts[0] + 8])[0]
        total = 0
        for index in range(entries):
            offset = stts[0] + 8 + index * 8
            total += struct.unpack(">I", data[offset:offset + 4])[0]
        return total or None
    return None


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def write_contact_sheet(target: dict[str, Any], detection: Detection, height: int = 200) -> Path | None:
    source = target["files"].get(detection.detect_folder)
    if source is None:
        return None
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        return None

    wanted: list[tuple[int, str]] = []
    for segment in detection.segments:
        wanted.append((segment.cut_start, f"r{segment.rep} cut in"))
        wanted.append((segment.active_start, f"r{segment.rep} hands up"))
        wanted.append((segment.active_end, f"r{segment.rep} hands down"))
        wanted.append((segment.cut_end, f"r{segment.rep} cut out"))
    if not wanted:
        capture.release()
        return None

    frames: dict[int, np.ndarray] = {}
    try:
        for index, _ in wanted:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok and frame is not None:
                scale = height / frame.shape[0]
                frames[index] = cv2.resize(frame, (max(1, int(frame.shape[1] * scale)), height))
    finally:
        capture.release()

    if not frames:
        return None

    width = max(frame.shape[1] for frame in frames.values())
    rows: list[np.ndarray] = []
    for start in range(0, len(wanted), 4):
        tiles = []
        for index, caption in wanted[start:start + 4]:
            tile = frames.get(index)
            if tile is None:
                tile = np.zeros((height, width, 3), dtype=np.uint8)
            elif tile.shape[1] != width:
                tile = cv2.copyMakeBorder(tile, 0, 0, 0, width - tile.shape[1], cv2.BORDER_CONSTANT)
            tile = tile.copy()
            cv2.rectangle(tile, (0, height - 22), (width, height), (0, 0, 0), -1)
            cv2.putText(tile, f"{caption} f{index}", (5, height - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        rows.append(np.hstack(tiles))

    sheet = np.vstack(rows)
    path = take_json_path(target["name"], detection.signer, detection.take).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite cannot handle non-ASCII paths on Windows and only signals it
    # through its return value, so encode in memory and let pathlib write.
    ok, buffer = cv2.imencode(".png", sheet)
    if not ok:
        return None
    path.write_bytes(buffer.tobytes())
    return path


def write_segments_csv(rows: list[dict[str, Any]]) -> Path:
    """Merge this run's rows into the index instead of replacing it.

    A run limited to one --slug must not wipe every other word's entries.
    """
    path = segments_csv_path()
    # Keyed by signer too: take numbers restart per signer, so without it one
    # person's take 001 would overwrite another's.
    def key_of(row: dict[str, Any]) -> tuple[str, int, int, int]:
        return (row["slug"], int(row.get("signer") or 0), int(row["take"]), int(row["rep"]))

    merged: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    merged[key_of(row)] = row
                except (KeyError, TypeError, ValueError):
                    continue
    for row in rows:
        merged[key_of(row)] = row

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SEGMENT_FIELDS)
        writer.writeheader()
        for key in sorted(merged):
            writer.writerow({name: merged[key].get(name, "") for name in SEGMENT_FIELDS})
    return path


def csv_rows_for(target: dict[str, Any], detection: Detection) -> list[dict[str, Any]]:
    folders = label_to_folder()
    rows = []
    for segment in detection.segments:
        row: dict[str, Any] = {
            "slug": detection.slug,
            "vocab_id": target["vocab_id"],
            "word": target["word"],
            "signer": detection.signer or "",
            "take": detection.take,
            "rep": segment.rep,
            "status": detection.status,
            "cut_start_frame": segment.cut_start,
            "cut_end_frame": segment.cut_end,
            "frames": segment.frames,
            "duration_s": round(segment.end_s - segment.start_s, 3),
        }
        for angle in ("left", "middle", "right"):
            folder = folders.get(angle)
            path = (
                segment_output_path(target["name"], detection.signer, folder, detection.take, segment.rep)
                if folder and folder in target["files"]
                else None
            )
            row[f"{angle}_path"] = (
                str(path.relative_to(PROJECT_ROOT)) if path is not None and path.exists() else ""
            )
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--slug", action="append", default=[], help="Limit to this vocab slug (repeatable).")
    parser.add_argument("--signer", action="append", default=[], type=int,
                        help="Limit to this signer ID (repeatable). Default: every signer.")
    parser.add_argument("--video", help="Detect on a single file instead of the recordings library.")
    parser.add_argument("--take", type=int, default=1, help="Take number to label --video output with.")
    parser.add_argument("--detect-only", action="store_true", help="Write boundaries, cut nothing.")
    parser.add_argument("--from-json", action="store_true", help="Cut using existing (possibly hand-edited) JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be cut.")
    parser.add_argument("--force", action="store_true", help="Overwrite segments that already exist.")
    parser.add_argument("--contact-sheet", action="store_true", help="Write a thumbnail strip per take.")
    parser.add_argument("--save-activity", action="store_true", help="Embed the per-frame signal in the JSON.")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel ffmpeg encodes (default 2).")
    parser.add_argument("--crf", type=int, default=20, help="libx264 quality, lower is better (default 20).")

    parser.add_argument("--detect-angle", default=getattr(config, "DETECT_ANGLE", "middle"),
                        help="Angle label to detect on, or 'auto' to pick the strongest signal.")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions expected per take (default 3).")
    parser.add_argument("--pre-roll", type=float, default=getattr(config, "SEGMENT_PRE_ROLL", 1.0),
                        help="Seconds kept before the hands rise (default 1.0).")
    parser.add_argument("--tail-pad", type=float, default=getattr(config, "SEGMENT_TAIL_PAD", 0.5),
                        help="Seconds kept after the hands drop (default 0.5).")
    parser.add_argument("--min-sign", type=float, default=0.7, help="Shortest accepted repetition, seconds.")
    parser.add_argument("--min-gap", type=float, default=0.4, help="Shortest gap that separates repetitions, seconds.")
    parser.add_argument("--max-gap", type=float, default=1.5, help="Widest merge gap tried when over-segmenting.")
    parser.add_argument("--high", type=float, default=0.55, help="Enter-active threshold, fraction of range.")
    parser.add_argument("--low", type=float, default=0.35, help="Leave-active threshold, fraction of range.")
    parser.add_argument("--min-span", type=float, default=0.5,
                        help="Smallest believable rest-to-peak range, in shoulder widths.")
    parser.add_argument("--median", type=int, default=5, help="Median filter width in frames.")
    parser.add_argument("--smooth", type=int, default=5, help="Moving average width in frames.")
    parser.add_argument("--visibility", type=float, default=0.5, help="Minimum shoulder landmark visibility.")
    parser.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2],
                        help="Pose model size: 0 lite, 1 full, 2 heavy (default 1).")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        targets = select_takes(args)
    except RuntimeError as exc:
        print(f"{exc}")
        return 1

    if not targets:
        print("No takes matched. Nothing to do.")
        print("Hint: every take under the recordings folder is processed; rejected takes")
        print("live in the garbage folder and are deliberately skipped.")
        return 0

    print(f"{len(targets)} take(s) selected.\n")
    csv_rows: list[dict[str, Any]] = []
    failures = 0
    manual = 0

    for target in targets:
        label = f"{target['name']} {target['signer_label']} take {target['take']:0{config.TAKE_DIGITS}d}"
        json_path = take_json_path(target["name"], target["signer"], target["take"])
        try:
            if args.from_json:
                if not json_path.exists():
                    raise RuntimeError(f"no boundaries file at {json_path}")
                detection = Detection.from_json(json.loads(json_path.read_text(encoding="utf-8")))
                # A boundaries file written before signers existed carries none,
                # and the clip paths are derived from the detection, not the
                # target -- so take the signer from the take being processed.
                detection.signer = target["signer"]
            else:
                detection = detect_take(target, args)
                json_path.parent.mkdir(parents=True, exist_ok=True)
                json_path.write_text(
                    json.dumps(detection.to_json(), indent=2, ensure_ascii=False), encoding="utf-8"
                )
        except RuntimeError as exc:
            print(f"  {label}: FAILED - {exc}")
            failures += 1
            continue

        summary = ", ".join(
            f"rep{segment.rep} f{segment.cut_start}-{segment.cut_end}"
            f" ({segment.end_s - segment.start_s:.2f}s)"
            for segment in detection.segments
        )
        print(f"  {label}: {detection.status} on {detection.detect_angle} | {summary or 'no segments'}")
        for warning in detection.warnings:
            print(f"      ! {warning}")
        if detection.status != "ok":
            manual += 1

        if args.contact_sheet:
            sheet = write_contact_sheet(target, detection)
            if sheet is not None:
                print(f"      contact sheet: {sheet}")

        if not args.detect_only and detection.segments:
            try:
                cut_take(target, detection, args)
            except RuntimeError as exc:
                print(f"      ! cutting failed - {exc}")
                failures += 1
                continue
            if not args.dry_run:
                for problem in verify_take(detection, target):
                    print(f"      ! {problem}")

        csv_rows.extend(csv_rows_for(target, detection))

    if csv_rows and not args.dry_run and not args.detect_only:
        print(f"\nIndex written to {write_segments_csv(csv_rows)}")
    print(f"\nDone. {len(targets) - failures} processed, {manual} need manual review, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
