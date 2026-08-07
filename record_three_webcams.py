#!/usr/bin/env python3
"""
Local browser app for recording and reviewing three webcam angles.

Run:
  python record_three_webcams.py
"""

from __future__ import annotations

import errno
import html
import json
import os
import csv
import re
import signal
import platform
import shutil
import subprocess
import struct
import sys
import threading
import traceback
import time
import urllib.request
import webbrowser
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from posixpath import normpath
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse
from zipfile import ZipFile
from xml.etree import ElementTree as ET

try:
    import fcntl
except ImportError:
    fcntl = None


def use_project_venv() -> None:
    venv_dir = Path(__file__).resolve().parent / ".venv"
    if Path(sys.prefix).resolve() == venv_dir.resolve():
        return
    # Only re-run when invoked as a script. For "python -c ..." or "python -m"
    # sys.argv does not hold a rebuildable command line.
    if not sys.argv or not Path(sys.argv[0]).is_file():
        return
    if os.name == "nt":
        # Windows keeps the interpreter in Scripts/, and os.execv hands the
        # console back to the shell straight away, so run the child through
        # to completion and pass its exit code on instead.
        venv_python = venv_dir / "Scripts" / "python.exe"
        if venv_python.exists():
            raise SystemExit(subprocess.run([str(venv_python), *sys.argv]).returncode)
        return
    venv_python = venv_dir / "bin" / "python"
    if venv_python.exists():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])


use_project_venv()

# Windows only: probing camera indices with CAP_ANY makes OpenCV try every
# backend, and the Orbbec depth plugin logs "Camera index out of range" for
# each index with no device behind it. Linux enumerates through V4L2 and never
# takes that path, so leave its backend priorities untouched.
# Must be set before cv2 is imported.
if os.name == "nt":
    os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")

import cv2
import numpy as np

import camera_config as config


PROJECT_ROOT = Path(__file__).resolve().parent

# DirectShow cannot be driven from two threads at once: probing camera indices
# while another thread opens a camera wedges both, and the app stops answering.
# Everything that creates or releases a VideoCapture takes this first.
CAMERA_IO_LOCK = threading.Lock()


def backend_value(name: str) -> int:
    if name == "v4l2":
        return cv2.CAP_V4L2
    if name == "dshow":
        return cv2.CAP_DSHOW
    if name == "msmf":
        return cv2.CAP_MSMF
    if name == "avfoundation":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def normalize_source(source: str, backend: int | None = None) -> int | str:
    """Resolve a stored camera source to something VideoCapture accepts.

    The backend matters: Media Foundation and DirectShow number the same
    cameras differently, so an index is only meaningful against the backend it
    was looked up for. Pass the backend the caller is about to open with;
    omitting it falls back to the global setting.
    """
    if source.isdigit():
        return int(source)
    if backend is None:
        backend = resolved_backend()
    if os.name == "nt":
        # DirectShow renumbers every camera whenever one is replugged, which
        # silently swaps left/right in the dataset. Cameras are therefore
        # stored by device name and resolved to today's index here -- the
        # Windows counterpart of Linux's /dev/v4l/by-id paths.
        if backend == cv2.CAP_MSMF:
            index = msmf_index_for(source)
            if index is not None:
                return index
            # DirectShow and Media Foundation enumerate cameras differently.
            # Returning a DirectShow index here could silently open the wrong
            # physical camera through MSMF, so leave this name unresolved.
            return source
        for index, device in enumerate(dshow_devices()):
            if source in (device["name"], device["alt"]):
                return index
    source_path = Path(source)
    if source_path.exists():
        try:
            resolved = source_path.resolve()
            match = re.fullmatch(r"/dev/video(\d+)", str(resolved))
            if match:
                return int(match.group(1))
        except OSError:
            pass
    match = re.fullmatch(r"/dev/video(\d+)", source)
    if match:
        return int(match.group(1))
    return source


def fourcc_value(value: str | None) -> int | None:
    if value is None or str(value).strip().lower() in {"", "none", "default"}:
        return None
    return cv2.VideoWriter_fourcc(*str(value)[:4].ljust(4))


def decode_fourcc(value: float) -> str:
    code = int(value)
    chars = [chr((code >> 8 * i) & 0xFF) for i in range(4)]
    return "".join(chars).strip()


def fit_frame(frame: np.ndarray, width: int) -> np.ndarray:
    if not width:
        return frame
    height, original_width = frame.shape[:2]
    preview_height = max(1, int(height * (width / original_width)))
    return cv2.resize(frame, (width, preview_height), interpolation=cv2.INTER_AREA)


MIN_WIDTH = int(getattr(config, "MIN_WIDTH", 1280))
MIN_HEIGHT = int(getattr(config, "MIN_HEIGHT", 720))
MIN_FPS = int(getattr(config, "MIN_FPS", 24))
PREFERRED_WIDTH = int(getattr(config, "PREFERRED_WIDTH", 1920))
PREFERRED_HEIGHT = int(getattr(config, "PREFERRED_HEIGHT", 1080))
PREFERRED_FPS = int(getattr(config, "PREFERRED_FPS", 30))

# The quality target is advisory by default. Below-target modes stay selectable
# and recording still starts, with a warning; some rigs cannot reach the target
# at all and refusing to record there makes the app useless. Flip this on for a
# rig that must never record below spec.
ENFORCE_QUALITY_FLOOR = bool(getattr(config, "ENFORCE_QUALITY_FLOOR", False))

QUALITY_FLOOR_TEXT = f"{MIN_WIDTH}x{MIN_HEIGHT} @ {MIN_FPS}fps"


def resolution_ok(width: Any, height: Any) -> bool:
    try:
        return int(width) >= MIN_WIDTH and int(height) >= MIN_HEIGHT
    except (TypeError, ValueError):
        return False


def fps_ok(fps: Any) -> bool:
    """Unknown fps passes here; the real value is verified against the open camera."""
    if fps in (None, "", 0):
        return True
    try:
        return float(fps) >= MIN_FPS
    except (TypeError, ValueError):
        return False


def mode_meets_floor(mode: dict[str, Any]) -> bool:
    if not resolution_ok(mode.get("width"), mode.get("height")):
        return False
    rates = mode.get("fps_values") or []
    return any(float(rate) >= MIN_FPS for rate in rates) if rates else True


def mode_rank(mode: dict[str, Any], fps: int | None) -> tuple:
    """Higher is better. Prefer the preferred size, then bigger, then ~30fps, then MJPG."""
    width = int(mode.get("width") or 0)
    height = int(mode.get("height") or 0)
    exact_size = 1 if (width, height) == (PREFERRED_WIDTH, PREFERRED_HEIGHT) else 0
    rate = float(fps or 0)
    exact_fps = 1 if rate == PREFERRED_FPS else 0
    # MJPG is compressed on the wire, so it costs far less USB bandwidth than YUYV.
    compressed = 1 if str(mode.get("fourcc", "")).upper() == "MJPG" else 0
    return (exact_size, width * height, exact_fps, rate, compressed)


def best_mode(modes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Best mode available, preferring the ones that clear the quality target.

    Below-target modes are ranked rather than skipped: a camera that cannot
    reach the target still needs something to recommend, and the target is
    advisory. Under ENFORCE_QUALITY_FLOOR they are skipped again, so "no
    recommendation" stays the honest answer when nothing is allowed.
    """
    best = None
    best_key = None
    for mode in modes:
        size_ok = resolution_ok(mode.get("width"), mode.get("height"))
        rates = [float(rate) for rate in (mode.get("fps_values") or [])] or [None]
        for rate in rates:
            meets = size_ok and (rate is None or rate >= MIN_FPS)
            if ENFORCE_QUALITY_FLOOR and not meets:
                continue
            key = (1 if meets else 0,) + mode_rank(mode, rate)
            if best_key is None or key > best_key:
                best_key = key
                best = {
                    "fourcc": mode.get("fourcc") or None,
                    "width": mode.get("width"),
                    "height": mode.get("height"),
                    "fps": int(rate) if rate else None,
                }
    return best


def below_target_warning(modes: list[dict[str, Any]]) -> str:
    """One sentence for a camera whose every mode sits under the target.

    Ranks the modes here rather than calling best_mode(), which returns None
    under ENFORCE_QUALITY_FLOOR -- and "best available" is exactly what the
    operator needs to read in that case.
    """
    best = None
    best_key = None
    for mode in modes:
        for rate in ([float(rate) for rate in (mode.get("fps_values") or [])] or [None]):
            key = mode_rank(mode, rate)
            if best_key is None or key > best_key:
                best_key = key
                best = (mode, rate)
    if not best:
        return f"No mode reaches the {QUALITY_FLOOR_TEXT} target."
    mode, rate = best
    detail = f"{mode.get('width')}x{mode.get('height')}"
    if rate:
        detail += f" @ {rate:g}fps"
    if mode.get("fourcc"):
        detail += f" {mode['fourcc']}"
    if ENFORCE_QUALITY_FLOOR:
        return (
            f"No mode reaches the {QUALITY_FLOOR_TEXT} target. Best available is {detail}. "
            "This camera cannot be used while ENFORCE_QUALITY_FLOOR is on."
        )
    return (
        f"Below the {QUALITY_FLOOR_TEXT} target -- best available is {detail}. "
        "Recording still works; the clips are just lower quality."
    )


def mixed_fps_warnings(cameras: list[dict[str, Any]]) -> list[str]:
    """Warn when the three angles are not on one frame rate.

    segment_takes.py detects repetition boundaries on one angle and applies
    them to all three by frame index. A 30fps angle and a 15fps angle start and
    stop together but end up with different frame counts, so frame N is a
    different instant per angle and every boundary lands in the wrong place.
    verify_take() does catch it -- but only after the clips are encoded.
    """
    rates: dict[float, list[str]] = {}
    for camera in cameras:
        fps = camera.get("fps")
        if fps in (None, "", 0):
            continue
        try:
            rates.setdefault(float(fps), []).append(str(camera.get("display_name") or camera.get("label")))
        except (TypeError, ValueError):
            continue
    if len(rates) < 2:
        return []
    detail = "; ".join(f"{', '.join(names)} at {rate:g}fps" for rate, names in sorted(rates.items()))
    return [
        f"The angles are not all on the same frame rate ({detail}). "
        "segment_takes.py cuts every angle by frame number, so the repetitions will not line up."
    ]


def floor_warnings(cameras: list[dict[str, Any]]) -> list[str]:
    """Below-target messages for the configured camera modes."""
    messages = []
    for camera in cameras:
        name = camera.get("display_name") or camera.get("label")
        if not resolution_ok(camera.get("width"), camera.get("height")):
            requested = f"{camera.get('width') or '?'}x{camera.get('height') or '?'}"
            messages.append(f"{name}: {requested} is below the {QUALITY_FLOOR_TEXT} target.")
        if not fps_ok(camera.get("fps")):
            messages.append(f"{name}: {camera.get('fps')}fps is below the {MIN_FPS}fps target.")
    return messages


def sanitize_vocab(value: str) -> str:
    cleaned = value.strip().lower()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9_-]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    return cleaned


def output_root() -> Path:
    root = Path(str(config.OUTPUT_ROOT)).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root.resolve()


def review_cache_root() -> Path:
    return (PROJECT_ROOT / ".review_cache").resolve()


def garbage_root() -> Path:
    """Where rejected takes go. Nothing this app writes is ever deleted.

    A relative GARBAGE_ROOT lands beside OUTPUT_ROOT rather than beside this
    file, so rejecting a take on a rig recording to a portable drive renames it
    on that drive instead of copying gigabytes back to the system disk.
    """
    path = Path(str(getattr(config, "GARBAGE_ROOT", "garbage"))).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (output_root().parent / path).resolve()


def configured_path(value: str) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def vocab_workbook_path() -> Path:
    return configured_path(getattr(config, "VOCAB_WORKBOOK", "run-check_วิดีโอ500คำ_ชุดละ10คำ.xlsx"))


def vocab_csv_path() -> Path:
    return configured_path(getattr(config, "VOCAB_CSV", "vocabulary.csv"))


def progress_csv_path() -> Path:
    return configured_path(getattr(config, "PROGRESS_CSV", "recording_progress.csv"))


def signers_csv_path() -> Path:
    return configured_path(getattr(config, "SIGNERS_CSV", "signers.csv"))


SIGNER_FIELDS = ["signer_id", "added_at", "notes"]
SIGNER_DIR = re.compile(r"^signer_0*(\d+)$")


def signer_digits() -> int:
    return max(1, int(getattr(config, "SIGNER_DIGITS", 2)))


def parse_signer(value: Any) -> int:
    """A signer ID is a plain positive number and nothing else."""
    text = str(value if value is not None else "").strip()
    if not text.isdigit() or int(text) < 1:
        raise ValueError("Choose a signer ID first (a whole number, 1 or higher).")
    return int(text)


def signer_folder(signer: int) -> str:
    return f"signer_{int(signer):0{signer_digits()}d}"


def signer_label(signer: int | None) -> str:
    """Label for a signer, including takes recorded before signers existed."""
    return f"signer {int(signer):0{signer_digits()}d}" if signer else "unassigned"


def signer_from_dir(name: str) -> int | None:
    match = SIGNER_DIR.match(name)
    return int(match.group(1)) if match and int(match.group(1)) >= 1 else None


def read_signer_rows() -> list[dict[str, str]]:
    path = signers_csv_path()
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        rows = []
        for row in csv.DictReader(file):
            try:
                row["signer_id"] = str(parse_signer(row.get("signer_id")))
            except ValueError:
                continue
            rows.append(row)
    return rows


def write_signer_rows(rows: list[dict[str, str]]) -> None:
    path = signers_csv_path()
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SIGNER_FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: int(item["signer_id"])):
            writer.writerow({field: row.get(field, "") for field in SIGNER_FIELDS})


def recorded_signers() -> set[int]:
    """Signers that have footage on disk, whether or not signers.csv knows them.

    Recordings copied in from another machine bring their own signer folders,
    and a dropdown that cannot offer those numbers would quietly start a
    parallel set of takes under a new ID.
    """
    found: set[int] = set()
    for root in (output_root(), garbage_root()):
        if not root.exists():
            continue
        for vocab_dir in root.iterdir():
            if not vocab_dir.is_dir():
                continue
            for child in vocab_dir.iterdir():
                signer = signer_from_dir(child.name) if child.is_dir() else None
                if signer:
                    found.add(signer)
    return found


def known_signers() -> list[int]:
    signers = {int(row["signer_id"]) for row in read_signer_rows()} | recorded_signers()
    if not signers:
        # A fresh checkout still needs something in the dropdown, and the first
        # signer on any rig is signer 1.
        add_signer(1)
        return [1]
    return sorted(signers)


def add_signer(signer: Any = None) -> int:
    """Register a signer ID. Without one, take the next unused number."""
    rows = read_signer_rows()
    taken = {int(row["signer_id"]) for row in rows} | recorded_signers()
    if signer is None or str(signer).strip() == "":
        number = next(candidate for candidate in count(1) if candidate not in taken)
    else:
        number = parse_signer(signer)
    if number not in {int(row["signer_id"]) for row in rows}:
        rows.append(
            {
                "signer_id": str(number),
                "added_at": datetime.now().isoformat(timespec="seconds"),
                "notes": "",
            }
        )
        write_signer_rows(rows)
    return number


def signer_options() -> list[dict[str, Any]]:
    """The signer dropdown, formatted server-side so one place decides digits."""
    return [{"id": signer, "label": signer_label(signer)} for signer in known_signers()]


def take_directory(root: Path, slug: str, signer: int | None, camera_folder: str) -> Path:
    """Where one angle of one signer's takes lives.

    Takes recorded before signers existed sit directly under the word, and are
    read from there rather than moved, so the folders committed as the example
    set stay where the README says they are.
    """
    if signer is None:
        return root / slug / camera_folder
    return root / slug / signer_folder(signer) / camera_folder


def take_filename(slug: str, signer: int | None, camera_folder: str, take: int) -> str:
    signer_part = f"{signer_folder(signer)}_" if signer else ""
    return (
        f"{slug}_{signer_part}{camera_folder}_take_{take:0{config.TAKE_DIGITS}d}"
        f"{config.VIDEO_EXTENSION}"
    )


def worksheet_target_path(target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return normpath("xl/" + target)


def cell_value(cell: ET.Element, shared_strings: list[str]) -> str:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(text.text or "" for text in cell.findall(".//a:t", ns)).strip()
    value = cell.find("a:v", ns)
    if value is None:
        return ""
    raw = value.text or ""
    if cell_type == "s":
        return shared_strings[int(raw)].strip()
    return raw.strip()


def column_name(cell_ref: str) -> str:
    return re.sub(r"\d+", "", cell_ref)


def load_shared_strings(zip_file: ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zip_file.namelist():
        return []
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    root = ET.fromstring(zip_file.read("xl/sharedStrings.xml"))
    strings = []
    for item in root.findall("a:si", ns):
        strings.append("".join(text.text or "" for text in item.findall(".//a:t", ns)))
    return strings


def parse_vocabulary_workbook() -> list[dict[str, str]]:
    workbook = vocab_workbook_path()
    if not workbook.exists():
        return []

    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns = {"a": main_ns}
    rows: list[dict[str, str]] = []

    with ZipFile(workbook) as zip_file:
        shared_strings = load_shared_strings(zip_file)
        workbook_xml = ET.fromstring(zip_file.read("xl/workbook.xml"))
        rels_xml = ET.fromstring(zip_file.read("xl/_rels/workbook.xml.rels"))
        rels = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_xml.findall(f"{{{pkg_rel_ns}}}Relationship")}

        sheet_path = ""
        for sheet in workbook_xml.findall("a:sheets/a:sheet", ns):
            name = sheet.attrib.get("name", "")
            if "เช็ครายคำ" in name:
                rel_id = sheet.attrib[f"{{{rel_ns}}}id"]
                sheet_path = worksheet_target_path(rels[rel_id])
                break
        if not sheet_path:
            return []

        sheet_xml = ET.fromstring(zip_file.read(sheet_path))
        for row in sheet_xml.findall("a:sheetData/a:row", ns):
            row_index = int(row.attrib.get("r", "0"))
            if row_index < 3:
                continue
            values: dict[str, str] = {}
            for cell in row.findall("a:c", ns):
                values[column_name(cell.attrib.get("r", ""))] = cell_value(cell, shared_strings)
            vocab_id = values.get("C", "")
            word = values.get("D", "")
            sequence = values.get("B", "")
            if not vocab_id or not word:
                continue
            rows.append(
                {
                    "set_no": values.get("A", ""),
                    "sequence": sequence,
                    "vocab_id": vocab_id,
                    "word": word,
                    "kind": values.get("E", ""),
                    "category": values.get("F", ""),
                    "mandatory": "yes" if int(float(sequence or 0)) <= 453 else "no",
                    "slug": sanitize_vocab(vocab_id),
                }
            )
    return rows


def write_vocabulary_csv(rows: list[dict[str, str]]) -> None:
    path = vocab_csv_path()
    fieldnames = ["set_no", "sequence", "vocab_id", "word", "kind", "category", "mandatory", "slug"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ensure_vocabulary_csv() -> None:
    workbook = vocab_workbook_path()
    csv_path = vocab_csv_path()
    if workbook.exists() and (not csv_path.exists() or workbook.stat().st_mtime > csv_path.stat().st_mtime):
        rows = parse_vocabulary_workbook()
        if rows:
            write_vocabulary_csv(rows)


def load_vocabulary() -> list[dict[str, str]]:
    ensure_vocabulary_csv()
    path = vocab_csv_path()
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def vocabulary_by_slug() -> dict[str, dict[str, str]]:
    return {row["slug"]: row for row in load_vocabulary()}


# A word is recorded or it is not; there is no approval step. Every take sitting
# under recordings/ is a valid take, and rejecting one moves it to garbage/,
# which is what takes it out of these counts.
PROGRESS_FIELDS = [
    "vocab_id",
    "slug",
    "word",
    "set_no",
    "sequence",
    "mandatory",
    "takes",
    "signers",
    "rejected_takes",
    "status",
    "updated_at",
    "notes",
]


def read_progress_rows() -> dict[str, dict[str, str]]:
    path = progress_csv_path()
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {row["slug"]: row for row in csv.DictReader(file)}


def write_progress_rows(rows: dict[str, dict[str, str]]) -> None:
    path = progress_csv_path()
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PROGRESS_FIELDS)
        writer.writeheader()
        for row in sorted(rows.values(), key=lambda item: int(float(item.get("sequence") or 999999))):
            writer.writerow({field: row.get(field, "") for field in PROGRESS_FIELDS})


def rejected_take_count(slug: str) -> int:
    """Takes moved to garbage/ for one word, counted from the folder itself.

    Nothing records a rejection in the CSV: the file's location is the record,
    so a take restored by hand stops being counted the moment it is moved back.
    """
    vocab_dir = garbage_root() / slug
    if not vocab_dir.exists():
        return 0
    take_pattern = re.compile(r"_take_(\d+)\.")
    keys = set()
    for path in vocab_dir.rglob(f"*{config.VIDEO_EXTENSION}"):
        match = take_pattern.search(path.name)
        if match:
            keys.add((path.parent.parent.name, int(match.group(1))))
    return len(keys)


def sync_progress_csv() -> dict[str, dict[str, str]]:
    vocab_rows = load_vocabulary()
    progress = read_progress_rows()
    library = scan_library(include_progress=False)
    # Only complete takes count: a take missing an angle cannot be used and
    # would otherwise make a word look finished when it needs re-recording.
    usable = {
        item["slug"]: [take for take in item["takes"] if take.get("complete", True)]
        for item in library
    }

    for vocab in vocab_rows:
        slug = vocab["slug"]
        row = progress.get(slug, {})
        takes = usable.get(slug, [])
        signers = sorted({take["signer"] for take in takes if take.get("signer")})
        newest = max((take.get("modified_at", "") for take in takes), default="")
        progress[slug] = {
            **row,
            "vocab_id": vocab["vocab_id"],
            "slug": slug,
            "word": vocab["word"],
            "set_no": vocab["set_no"],
            "sequence": vocab["sequence"],
            "mandatory": vocab["mandatory"],
            "takes": str(len(takes)),
            "signers": "|".join(str(signer) for signer in signers),
            "rejected_takes": str(rejected_take_count(slug)),
            "status": "recorded" if takes else "not_recorded",
            "updated_at": newest,
        }

    write_progress_rows(progress)
    return progress


def find_take(slug: str, signer: int | None, take: int) -> dict[str, Any]:
    library = {item["slug"]: item for item in scan_library(include_progress=False)}
    vocab = library.get(slug)
    if not vocab:
        raise ValueError("Unknown vocabulary item.")
    for item in vocab.get("takes", []):
        if item["signer"] == signer and int(item["take"]) == take:
            return item
    raise ValueError(f"{signer_label(signer)} has no take {take} for this word.")


def free_destination(path: Path) -> Path:
    """A path that will not overwrite anything.

    next_take_number() counts garbage as well as recordings, so a take number
    is never handed out twice and this should never fire. It exists so that a
    folder restored by hand and re-rejected cannot silently destroy the copy
    already sitting there.
    """
    if not path.exists():
        return path
    for attempt in count(2):
        candidate = path.with_name(f"{path.stem}_dup{attempt}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("unreachable")


def prune_empty_dirs(directory: Path, stop: Path) -> None:
    """Remove the emptied folders a take leaves behind, never past `stop`."""
    while directory != stop and stop in directory.parents:
        try:
            directory.rmdir()
        except OSError:
            return
        directory = directory.parent


def reject_take(slug: str, signer: int | None, take: int) -> dict[str, Any]:
    """Move a take out of the library instead of deleting it.

    The files are moved, not copied: one take must never exist in two places,
    or a later pass over garbage/ would re-import footage that is still live.
    """
    selected = find_take(slug, signer, take)
    root = output_root()
    garbage = garbage_root()

    moved: list[str] = []
    for file_info in selected["files"]:
        source = Path(file_info["path"]).resolve()
        if root not in source.parents or not source.is_file():
            continue

        destination = free_destination(garbage / source.relative_to(root))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        moved.append(str(destination))

        # The review transcode is a cache of a file that is no longer in the
        # library, and ensure_review_proxy() rebuilds it from scratch if the
        # take is ever restored.
        proxy = review_proxy_path(source)
        if proxy.exists() and proxy.is_file():
            proxy.unlink()

        prune_empty_dirs(source.parent, root)

    progress = sync_progress_csv()
    return {
        "moved": moved,
        "garbage_root": str(garbage),
        "progress": progress.get(slug, {}),
    }


def ioctl_request(direction: int, request_type: str, number: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord(request_type) << 8) | number


VIDIOC_ENUM_FMT = ioctl_request(3, "V", 2, 64)
VIDIOC_ENUM_FRAMESIZES = ioctl_request(3, "V", 74, 44)
VIDIOC_ENUM_FRAMEINTERVALS = ioctl_request(3, "V", 75, 52)
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_FRMSIZE_TYPE_DISCRETE = 1
V4L2_FRMIVAL_TYPE_DISCRETE = 1


def fourcc_from_int(value: int) -> str:
    return "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4)).strip()


def fourcc_to_int(value: str) -> int:
    raw = value[:4].ljust(4).encode("latin1")
    return raw[0] | (raw[1] << 8) | (raw[2] << 16) | (raw[3] << 24)


def clean_device_name(value: str) -> str:
    value = value.replace("usb-", "")
    value = re.sub(r"-video-index\d+$", "", value)
    value = re.sub(r"_[0-9A-F]{6,}$", "", value)
    value = value.replace("_", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def device_name_from_sysfs(device: Path) -> str:
    name_path = Path("/sys/class/video4linux") / device.name / "name"
    try:
        return name_path.read_text(encoding="utf-8").strip()
    except OSError:
        return device.name


def device_name_map() -> dict[str, str]:
    names: dict[str, str] = {}
    by_id = Path("/dev/v4l/by-id")
    if by_id.exists():
        for link in by_id.iterdir():
            try:
                target = str(link.resolve())
            except OSError:
                continue
            if target not in names or "video-index0" in link.name:
                names[target] = clean_device_name(link.name)
    return names


def stable_device_map() -> dict[str, str]:
    stable: dict[str, str] = {}
    by_id = Path("/dev/v4l/by-id")
    if by_id.exists():
        for link in by_id.iterdir():
            try:
                stable[str(link.resolve())] = str(link)
            except OSError:
                continue
    return stable


def device_stream_info(name: str, modes: list[dict[str, Any]]) -> dict[str, Any]:
    if not modes:
        return {
            "kind": "No capture stream",
            "recordable": False,
            "warning": "No normal video modes reported. This is usually a metadata/dead node.",
        }

    lower_name = name.lower()
    fourccs = {str(mode.get("fourcc", "")).strip().upper() for mode in modes}
    descriptions = " ".join(str(mode.get("description", "")) for mode in modes).lower()
    is_realsense = "realsense" in lower_name

    if is_realsense and ("Z16" in fourccs or "depth" in descriptions):
        return {
            "kind": "RealSense depth",
            "recordable": False,
            "warning": "Depth stream, not normal color video.",
        }
    if is_realsense and ("YUYV" in fourccs or "MJPG" in fourccs):
        return {
            "kind": "RealSense color",
            "recordable": True,
            "warning": "",
        }
    if is_realsense and (fourccs & {"GREY", "Y8", "Y8I", "Y10", "Y12"}):
        return {
            "kind": "RealSense infrared/mono",
            "recordable": False,
            "warning": "Infrared/mono stream. It can look black-and-white, dotted, or speckled.",
        }

    return {
        "kind": "Color camera",
        "recordable": True,
        "warning": "",
    }


def enumerate_modes(device: str) -> list[dict[str, Any]]:
    if fcntl is None or platform.system() != "Linux":
        return []
    path = Path(device)
    if not path.exists():
        return []

    modes: list[dict[str, Any]] = []
    try:
        fd = os.open(str(path), os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return []

    try:
        fmt_index = 0
        while True:
            fmt_buffer = bytearray(struct.pack("=III32sII3I", fmt_index, V4L2_BUF_TYPE_VIDEO_CAPTURE, 0, b"", 0, 0, 0, 0, 0))
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, fmt_buffer, True)
            except OSError:
                break

            unpacked_fmt = struct.unpack("=III32sII3I", fmt_buffer)
            description = unpacked_fmt[3].split(b"\0", 1)[0].decode("utf-8", "replace")
            pixel_format = unpacked_fmt[4]
            fourcc = fourcc_from_int(pixel_format)

            size_index = 0
            while True:
                size_buffer = bytearray(struct.pack("=III6I2I", size_index, pixel_format, 0, 0, 0, 0, 0, 0, 0, 0, 0))
                try:
                    fcntl.ioctl(fd, VIDIOC_ENUM_FRAMESIZES, size_buffer, True)
                except OSError:
                    break

                size_values = struct.unpack("=III6I2I", size_buffer)
                size_type = size_values[2]
                if size_type == V4L2_FRMSIZE_TYPE_DISCRETE:
                    width = size_values[3]
                    height = size_values[4]
                    fps_values = enumerate_frame_rates(fd, pixel_format, width, height)
                    modes.append(
                        {
                            "fourcc": fourcc,
                            "description": description,
                            "width": width,
                            "height": height,
                            "fps_values": fps_values,
                        }
                    )
                size_index += 1
            fmt_index += 1
    finally:
        os.close(fd)

    modes.sort(key=lambda item: (item["width"] * item["height"], max(item["fps_values"] or [0])), reverse=True)
    return modes


def enumerate_frame_rates(fd: int, pixel_format: int, width: int, height: int) -> list[int]:
    rates: list[int] = []
    interval_index = 0
    while True:
        buffer = bytearray(struct.pack("=IIIII6I2I", interval_index, pixel_format, width, height, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        try:
            fcntl.ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, buffer, True)
        except OSError:
            break
        values = struct.unpack("=IIIII6I2I", buffer)
        interval_type = values[4]
        numerator = values[5]
        denominator = values[6]
        if interval_type == V4L2_FRMIVAL_TYPE_DISCRETE and numerator:
            rates.append(round(denominator / numerator))
        interval_index += 1
    return sorted(set(rates), reverse=True)


def list_camera_devices() -> list[dict[str, Any]]:
    if platform.system() != "Linux":
        if platform.system() == "Windows":
            # Real names and full mode lists, so Settings can offer something
            # other than whatever the camera happened to negotiate.
            detailed = list_dshow_camera_devices()
            if detailed:
                return detailed
        return list_generic_camera_devices()

    names = device_name_map()
    stable_paths = stable_device_map()
    devices = []
    for device in sorted(Path("/dev").glob("video*"), key=lambda item: int(re.sub(r"\D", "", item.name) or 0)):
        path = str(device)
        modes = enumerate_modes(path)
        name = names.get(path, device_name_from_sysfs(device))
        stream = device_stream_info(name, modes)
        for mode in modes:
            mode["meets_floor"] = mode_meets_floor(mode)
        qualifying = [mode for mode in modes if mode["meets_floor"]]
        recommended = best_mode(modes) if stream["recordable"] else None
        warning = stream["warning"]
        if stream["recordable"] and not qualifying:
            warning = below_target_warning(modes)
        devices.append(
            {
                "path": path,
                "source": stable_paths.get(path, path),
                "name": name,
                "modes": modes,
                "usable": bool(modes) and bool(stream["recordable"]),
                # "recordable" answers "is this colour video?", not "is it good
                # enough?". A camera under the target stays selectable and
                # carries the warning instead.
                "recordable": bool(stream["recordable"]) and (bool(qualifying) or not ENFORCE_QUALITY_FLOOR),
                "kind": stream["kind"],
                "warning": warning,
                "recommended": recommended,
                "stable": path in stable_paths,
            }
        )
    return devices


# DirectShow exposes every media type a camera supports, but OpenCV gives no
# way to read them, so Settings could only ever show the mode already
# negotiated. ffmpeg can enumerate them, and we already depend on it.
DSHOW_DEVICE_LINE = re.compile(r'"([^"]+)"\s*\((video|audio)\)')
DSHOW_ALT_LINE = re.compile(r'Alternative name\s+"([^"]+)"')
DSHOW_MODE_LINE = re.compile(
    r"(?:vcodec|pixel_format)=(\S+)\s+"
    r"min s=(\d+)x(\d+) fps=([\d.]+)\s+"
    r"max s=(\d+)x(\d+) fps=([\d.]+)"
)
FFMPEG_FOURCC = {"mjpeg": "MJPG", "yuyv422": "YUY2", "uyvy422": "UYVY", "nv12": "NV12"}
STANDARD_RATES = (60, 50, 30, 25, 24, 20, 15, 10, 5)

DSHOW_DEVICE_CACHE: list[dict[str, str]] = []
DSHOW_MODE_CACHE: dict[str, list[dict[str, Any]]] = {}


def run_ffmpeg_probe(args: list[str]) -> str:
    """DirectShow enumeration reports on stderr and exits non-zero by design."""
    try:
        result = subprocess.run(
            [ffmpeg_binary(), "-hide_banner", *args],
            capture_output=True, text=True, timeout=30,
        )
    except (RuntimeError, OSError, subprocess.SubprocessError):
        return ""
    return result.stderr or ""


def dshow_devices(refresh: bool = False) -> list[dict[str, str]]:
    """Video capture devices in DirectShow order, which is OpenCV's index order.

    Each entry carries the friendly name and the PnP "alternative name". Two
    cameras of the same model share a friendly name, and a rig built from three
    identical webcams would be unresolvable by name alone; the alternative name
    encodes the USB path and stays unique.
    """
    global DSHOW_DEVICE_CACHE
    if DSHOW_DEVICE_CACHE and not refresh:
        return DSHOW_DEVICE_CACHE

    output = run_ffmpeg_probe(["-list_devices", "true", "-f", "dshow", "-i", "dummy"])
    devices: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in output.splitlines():
        device = DSHOW_DEVICE_LINE.search(line)
        if device:
            name, kind = device.groups()
            current = {"name": name, "alt": ""} if kind == "video" else None
            if current is not None:
                devices.append(current)
            continue
        alt = DSHOW_ALT_LINE.search(line)
        if alt and current is not None and not current["alt"]:
            current["alt"] = alt.group(1)

    DSHOW_DEVICE_CACHE = devices
    return devices


def dshow_device_names(refresh: bool = False) -> list[str]:
    return [device["name"] for device in dshow_devices(refresh)]


def dshow_device_key(index: int) -> str:
    """Stable identifier for a camera: its name, or its USB path if ambiguous."""
    devices = dshow_devices()
    if index >= len(devices):
        return str(index)
    device = devices[index]
    duplicated = sum(1 for other in devices if other["name"] == device["name"]) > 1
    return device["alt"] if duplicated and device["alt"] else device["name"]


def dshow_modes(name: str, refresh: bool = False) -> list[dict[str, Any]]:
    """Every resolution/format the camera advertises, not just the current one."""
    if name in DSHOW_MODE_CACHE and not refresh:
        return DSHOW_MODE_CACHE[name]

    output = run_ffmpeg_probe(["-list_options", "true", "-f", "dshow", "-i", f"video={name}"])
    collected: dict[tuple[str, int, int], dict[str, Any]] = {}
    for raw_format, _, _, min_fps, width, height, max_fps in DSHOW_MODE_LINE.findall(output):
        fourcc = FFMPEG_FOURCC.get(raw_format, raw_format[:4].upper())
        low, high = float(min_fps), float(max_fps)
        rates = [rate for rate in STANDARD_RATES if low - 0.5 <= rate <= high + 0.5]
        if not rates:
            rates = [max(1, int(round(high)))]
        key = (fourcc, int(width), int(height))
        entry = collected.setdefault(
            key,
            {"fourcc": fourcc, "description": raw_format,
             "width": int(width), "height": int(height), "fps_values": []},
        )
        entry["fps_values"] = sorted(set(entry["fps_values"]) | set(rates), reverse=True)

    modes = sorted(
        collected.values(),
        key=lambda mode: (mode["width"] * mode["height"], max(mode["fps_values"])),
        reverse=True,
    )
    for mode in modes:
        mode["meets_floor"] = mode_meets_floor(mode)
    if modes:
        DSHOW_MODE_CACHE[name] = modes
    return modes


# Rates below this are listed by cameras that advertise a wide range, but they
# are useless for sign capture -- motion blur at 10fps ruins the hand shape.
# Kept only when a camera offers nothing faster.
USABLE_FPS_FLOOR = 15

# A camera advertising 15-60fps gets expanded into 15/20/24/25/30/50/60, which
# is seven near-identical menu rows per resolution. Nobody picks 24 over 25 for
# this dataset; the choices that matter are "as fast as it goes" and the two
# round numbers every angle can agree on, since the three angles must share one
# frame rate. Anything outside this set survives only as a camera's maximum.
COMMON_RATES = (120, 60, 30, 15)


def collapse_dshow_modes(modes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge away the pixel format, because Windows will not let us pick it.

    Measured on this machine: asking CAP_DSHOW for MJPG at 1280x720 returns
    YUY2, and CAP_MSMF reports no fourcc at all. Neither Windows backend
    honours CAP_PROP_FOURCC, so two menu entries differing only by format issue
    exactly the same VideoCapture calls and give exactly the same stream.
    Listing both doubles the menu and makes it look as though one is faster --
    what actually differs is the resolution each format happens to be offered
    at, since MJPG is usually advertised at sizes YUY2 is not.

    So collapse to one entry per resolution and leave fourcc unset, letting the
    backend negotiate whatever that resolution needs. Only called from the
    Windows enumeration path; V4L2 does honour the request, and MJPG there is
    what makes 1080p30 fit on USB 2.0, so its list is left alone.
    """
    merged: dict[tuple[int, int], dict[str, Any]] = {}
    for mode in modes:
        width, height = int(mode["width"]), int(mode["height"])
        entry = merged.setdefault(
            (width, height),
            {"fourcc": None, "width": width, "height": height, "fps_values": [], "formats": []},
        )
        entry["fps_values"] = sorted(set(entry["fps_values"]) | set(mode["fps_values"]), reverse=True)
        if mode.get("fourcc") and mode["fourcc"] not in entry["formats"]:
            entry["formats"].append(mode["fourcc"])

    collapsed = []
    for entry in merged.values():
        usable = [rate for rate in entry["fps_values"] if rate >= USABLE_FPS_FLOOR]
        usable = usable or entry["fps_values"][:1]
        # Always keep the fastest, even when it is an odd number like 300.
        trimmed = [rate for rate in usable if rate in COMMON_RATES or rate == usable[0]]
        entry["fps_values"] = trimmed or usable[:1]
        entry["description"] = "/".join(entry.pop("formats")) or "negotiated"
        entry["meets_floor"] = mode_meets_floor(entry)
        collapsed.append(entry)
    return sorted(
        collapsed,
        key=lambda mode: (mode["width"] * mode["height"], max(mode["fps_values"])),
        reverse=True,
    )


MSMF_INDEX_CACHE: dict[str, int | None] = {}
MSMF_PROBE_LIMIT = 10  # same ceiling list_generic_camera_devices() uses
MSMF_PROBE_TIMEOUT_SECONDS = 10.0
MSMF_PROBE_ATTEMPTS = 2
MSMF_INDEX_SCAN_COMPLETE = False


def probe_msmf_index(index: int) -> tuple[int, int] | None:
    """Fingerprint one MSMF index in a disposable, time-bounded process.

    Some Windows camera drivers never return from VideoCapture(..., CAP_MSMF).
    A Python thread cannot interrupt that native call, so probing in this
    process would freeze the recorder before its web server starts. A child
    process gives the parent something it can terminate after a fixed timeout.
    """
    command = [sys.executable, str(Path(__file__).resolve()), "--probe-msmf-index", str(index)]
    for attempt in range(1, MSMF_PROBE_ATTEMPTS + 1):
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=MSMF_PROBE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            if attempt < MSMF_PROBE_ATTEMPTS:
                print(
                    f"MSMF camera index {index} timed out; retrying "
                    f"({attempt + 1}/{MSMF_PROBE_ATTEMPTS})...",
                    flush=True,
                )
                continue
            print(
                f"MSMF camera index {index} did not respond within "
                f"{MSMF_PROBE_TIMEOUT_SECONDS:g}s; skipping it.",
                flush=True,
            )
            return None
        except OSError as exc:
            print(f"Could not probe MSMF camera index {index}: {exc}", flush=True)
            return None
        break

    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        if not payload.get("opened"):
            return None
        return int(payload["width"]), int(payload["height"])
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def msmf_probe_process(index: int) -> int:
    """Child-process entry point used only by probe_msmf_index()."""
    with quiet_opencv():
        capture = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not capture.isOpened():
            capture.release()
            print(json.dumps({"opened": False}), flush=True)
            return 0
        try:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 99999)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 99999)
            print(
                json.dumps(
                    {
                        "opened": True,
                        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    }
                ),
                flush=True,
            )
            return 0
        finally:
            capture.release()


def msmf_index_for(name: str) -> int | None:
    """Find the Media Foundation index of a camera known only by its name.

    OpenCV exposes no device-name API, and Media Foundation does not enumerate
    in DirectShow's order -- on the test machine dshow[1]/dshow[3] are
    msmf[2]/msmf[0]. Since ffmpeg only reports DirectShow names, the two lists
    are matched by fingerprint: ask each MSMF index for an impossible
    resolution, and whatever it clamps to is that camera's maximum, which is
    compared against the mode list ffmpeg gave for each named device.

    Worth the trouble because Media Foundation is dramatically faster on
    bandwidth-limited webcams -- measured 30fps at 1080p where DirectShow
    manages 3.4 -- and picking cameras by raw index would silently reassign
    left/right on the next replug. Returns None when the fingerprint is
    ambiguous or nothing matches, and the caller falls back to the name.
    """
    global MSMF_INDEX_SCAN_COMPLETE
    if name in MSMF_INDEX_CACHE or MSMF_INDEX_SCAN_COMPLETE:
        return MSMF_INDEX_CACHE.get(name)

    sizes: dict[tuple[int, int], list[str]] = {}
    device_names = dshow_device_names()
    target_names = {
        str(camera.get("source"))
        for camera in config.CAMERAS
        if camera_backend(camera) == cv2.CAP_MSMF
        and not str(camera.get("source", "")).isdigit()
    }
    for device_name in device_names:
        if target_names and device_name not in target_names:
            continue
        modes = dshow_modes(device_name)
        if not modes:
            continue
        biggest = max((int(mode["width"]), int(mode["height"])) for mode in modes)
        sizes.setdefault(biggest, []).append(device_name)

    with CAMERA_IO_LOCK:
        # MSMF may order the devices differently, but it cannot need more slots
        # than the number of video interfaces DirectShow just reported. Avoid
        # spending several seconds opening guaranteed-empty indexes 5..9 on a
        # five-device machine.
        probe_count = min(MSMF_PROBE_LIMIT, len(device_names))
        for index in range(probe_count):
            print(f"Probing MSMF camera index {index + 1}/{probe_count}...", flush=True)
            fingerprint = probe_msmf_index(index)
            if fingerprint is None:
                continue
            # Only a fingerprint unique to one camera can be trusted.
            matches = sizes.get(fingerprint, [])
            if len(matches) == 1:
                MSMF_INDEX_CACHE.setdefault(matches[0], index)
            resolved_targets = {
                target
                for target in target_names
                if MSMF_INDEX_CACHE.get(target) is not None
            }
            if target_names and resolved_targets == target_names:
                break

    # Cache misses too. Otherwise an ambiguous or unresponsive camera repeats
    # the entire ten-index scan for every configured camera name.
    for device_name in device_names:
        MSMF_INDEX_CACHE.setdefault(device_name, None)
    MSMF_INDEX_SCAN_COMPLETE = True
    return MSMF_INDEX_CACHE.get(name)


def list_dshow_camera_devices() -> list[dict[str, Any]]:
    names = dshow_device_names()
    if not names:
        return []

    devices = []
    for index, name in enumerate(names):
        modes = collapse_dshow_modes(dshow_modes(name))
        # The RealSense exposes a separate depth node that looks like a camera
        # but never produces colour video.
        lowered = name.lower()
        is_depth = "depth" in lowered and "rgb" not in lowered
        qualifying = [mode for mode in modes if mode.get("meets_floor")]
        if is_depth:
            warning = "Depth stream, not normal colour video."
        elif not modes:
            warning = "Could not read this camera's modes; it may be in use."
        elif not qualifying:
            warning = below_target_warning(modes)
        else:
            warning = ""
        devices.append(
            {
                "path": str(index),
                # Stored in the config by identity, not index, so replugging a
                # camera cannot silently reassign left/middle/right.
                "source": dshow_device_key(index),
                "name": name,
                "modes": modes,
                "usable": bool(modes) and not is_depth,
                "recordable": not is_depth and (bool(qualifying) or not ENFORCE_QUALITY_FLOOR),
                "kind": "Depth stream" if is_depth else "Color camera",
                "warning": warning,
                # None only when nothing is allowed, which is the honest answer.
                "recommended": best_mode(modes),
                "stable": False,
            }
        )
    return devices


def resolve_backend_name(name: str | None) -> int:
    """Turn a backend name into a CAP_* constant, resolving "auto" per platform.

    CAP_ANY makes OpenCV try every backend for every index, which is slow and
    noisy on Windows and often settles on MSMF. DirectShow is the dependable
    choice there. Linux and macOS keep whatever backend_value() decides.
    """
    if platform.system() == "Windows" and name in {"auto", "", None}:
        return cv2.CAP_DSHOW
    return backend_value(name)


def resolved_backend() -> int:
    """The machine-wide backend, used by anything not tied to one camera."""
    return resolve_backend_name(config.CAMERA_BACKEND)


def camera_backend(camera: dict[str, Any]) -> int:
    """Backend for one camera, falling back to the machine-wide setting.

    Windows serves the same hardware through two capture stacks that disagree
    about both which devices exist and how fast they run, and no single choice
    suits every camera: Media Foundation is dramatically quicker on
    bandwidth-limited webcams, while some devices only ever present a working
    filter to DirectShow. Pinning the backend per camera means one awkward
    device no longer decides how the other two are opened.

    An empty or missing value means "follow the machine-wide setting", so
    cameras saved before this existed keep behaving exactly as they did.
    """
    name = camera.get("backend")
    if name is None or str(name).strip().lower() in {"", "default"}:
        return resolved_backend()
    return resolve_backend_name(str(name).strip().lower())


@contextmanager
def quiet_opencv() -> Any:
    """Silence OpenCV while probing: a missing index is expected, not an error."""
    try:
        logs = cv2.utils.logging
        previous = logs.getLogLevel()
        logs.setLogLevel(logs.LOG_LEVEL_SILENT)
    except AttributeError:
        yield
        return
    try:
        yield
    finally:
        logs.setLogLevel(previous)


def live_camera_sources() -> dict[str, dict[str, Any]]:
    """Sources currently held open by a worker, with the mode they reported."""
    with STATE.lock:
        return {str(worker.camera.get("source")): dict(worker.actual) for worker in STATE.workers}


def list_generic_camera_devices(limit: int = 10) -> list[dict[str, Any]]:
    backend = resolved_backend()
    live = live_camera_sources()
    devices = []
    for index in range(limit):
        source = str(index)
        if source in live:
            # Already open by a worker. Probing it would fight the driver for
            # the device, so report what the worker sees instead.
            actual = live[source]
            fps = actual.get("fps") or 0
            mode = {
                "fourcc": actual.get("fourcc", ""),
                "description": "Currently open",
                "width": actual.get("width", 0),
                "height": actual.get("height", 0),
                "fps_values": [int(fps) if fps > 0 else 30],
            }
            mode["meets_floor"] = mode_meets_floor(mode)
            devices.append(
                {
                    "path": source,
                    "source": source,
                    "name": f"Camera {index} (in use)",
                    "modes": [mode],
                    "usable": True,
                    "recordable": True,
                    "kind": "Color camera",
                    "warning": "" if mode["meets_floor"] else below_target_warning([mode]),
                    "recommended": best_mode([mode]),
                    "stable": False,
                }
            )
            continue
        with quiet_opencv(), CAMERA_IO_LOCK:
            capture = cv2.VideoCapture(index, backend)
            ok = capture.isOpened()
        if ok:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = round(float(capture.get(cv2.CAP_PROP_FPS)), 2)
            # DSHOW reports -1 fps until a frame is read; don't surface that.
            modes = [{"fourcc": "", "description": "Current/default", "width": width,
                      "height": height, "fps_values": [int(fps) if fps > 0 else 30]}]
        capture.release()
        if ok:
            for mode in modes:
                mode["meets_floor"] = mode_meets_floor(mode)
            qualifying = [mode for mode in modes if mode["meets_floor"]]
            devices.append(
                {
                    "path": str(index),
                    "source": str(index),
                    "name": f"Camera {index}",
                    "modes": modes,
                    # This path only runs where V4L2 enumeration is unavailable,
                    # so `modes` holds the one mode the camera is negotiating
                    # right now, not a capability list. A camera sitting at
                    # 640x480 may still do 720p, and marking it unrecordable
                    # would grey out every option with no better mode to pick.
                    # Keep it selectable and carry the warning.
                    "usable": True,
                    "recordable": True,
                    "kind": "Color camera",
                    "warning": "" if qualifying else below_target_warning(modes),
                    "recommended": best_mode(modes),
                    "stable": False,
                }
            )
    return devices


def next_take_number(vocab: str, signer: int) -> int:
    """Next take number for one signer's set of takes for one word.

    Take numbers run per signer, so two people signing the same word both start
    at take 1 and neither has to know the other exists. Garbage counts too: a
    number is never reused, which keeps a rejected take and its replacement
    distinguishable and stops the move into garbage/ from colliding.
    """
    pattern = re.compile(r"_take_(\d+)\.")
    max_take = 0
    for root in (output_root(), garbage_root()):
        vocab_root = root / vocab / signer_folder(signer)
        if not vocab_root.exists():
            continue
        for path in vocab_root.rglob("*"):
            if not path.is_file():
                continue
            match = pattern.search(path.name)
            if match:
                max_take = max(max_take, int(match.group(1)))
    return max_take + 1


def describe_capture(capture: cv2.VideoCapture) -> dict[str, Any]:
    return {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(float(capture.get(cv2.CAP_PROP_FPS)), 2),
        "fourcc": decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC)),
    }


def open_capture(camera: dict[str, Any]) -> cv2.VideoCapture:
    source = str(camera["source"])
    backend = camera_backend(camera)
    # Resolve against the same backend we are about to open with: the two
    # Windows stacks number cameras differently, so an index looked up for one
    # points at the wrong device in the other.
    resolved = normalize_source(source, backend)
    if os.name == "nt" and isinstance(resolved, str) and not source.isdigit():
        if backend == cv2.CAP_MSMF:
            msmf_error = RuntimeError(
                f"could not resolve '{source}' to a responsive MSMF camera; "
                "this device may need the dshow backend"
            )
            # MSMF can leave a USB camera temporarily wedged after a process
            # restart. The same named device is still valid through DirectShow,
            # and mixing backends is supported by this rig, so recover that one
            # camera instead of making the whole set incomplete.
            fallback = normalize_source(source, cv2.CAP_DSHOW)
            if isinstance(fallback, str):
                raise msmf_error
            backend = cv2.CAP_DSHOW
            resolved = fallback
            print(
                f"{camera['display_name']}: MSMF did not respond; falling back to dshow.",
                flush=True,
            )
        else:
            raise RuntimeError(f"'{source}' is not connected")
    with CAMERA_IO_LOCK:
        capture = cv2.VideoCapture(resolved, backend)
        if not capture.isOpened():
            # Never configure a handle that did not open. Media Foundation can
            # block forever inside capture.set() on a device another process
            # holds, and it blocks while owning CAMERA_IO_LOCK, so the whole app
            # freezes with no message. Hand it back and let the caller report it.
            return capture
        fourcc = fourcc_value(camera.get("fourcc"))
        if fourcc is not None:
            capture.set(cv2.CAP_PROP_FOURCC, fourcc)
        if camera.get("width"):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera["width"]))
        if camera.get("height"):
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera["height"]))
        if camera.get("fps"):
            capture.set(cv2.CAP_PROP_FPS, int(camera["fps"]))
        return capture


def numeric_or_none(value: Any) -> int | None:
    text = str(value).strip()
    if text.lower() in {"", "none", "default"}:
        return None
    return int(text) if text else None


def string_or_none(value: Any) -> str | None:
    text = str(value).strip()
    return text if text else None


DEVICE_CACHE: list[dict[str, Any]] = []


def known_devices() -> list[dict[str, Any]]:
    """Device list, skipping the scan while cameras are being reopened.

    A scan started mid-reopen would queue behind every camera open and leave
    the browser waiting long enough to give up on the request.
    """
    global DEVICE_CACHE
    if STATE.reopening:
        return DEVICE_CACHE
    DEVICE_CACHE = list_camera_devices()
    return DEVICE_CACHE


def current_settings() -> dict[str, Any]:
    return {
        "backend": config.CAMERA_BACKEND,
        "output_root": config.OUTPUT_ROOT,
        "video_extension": config.VIDEO_EXTENSION,
        "video_codec": config.VIDEO_CODEC,
        "take_digits": config.TAKE_DIGITS,
        "preview_jpeg_width": config.PREVIEW_JPEG_WIDTH,
        "preview_jpeg_quality": config.PREVIEW_JPEG_QUALITY,
        "preview_fps": config.PREVIEW_FPS,
        "cameras": config.CAMERAS,
        "devices": known_devices(),
        "vocabulary_count": len(load_vocabulary()),
        "limits": {
            "min_width": MIN_WIDTH,
            "min_height": MIN_HEIGHT,
            "min_fps": MIN_FPS,
            "text": QUALITY_FLOOR_TEXT,
            "enforce": ENFORCE_QUALITY_FLOOR,
        },
    }


def changed_camera_labels(
    old_cameras: list[dict[str, Any]],
    new_cameras: list[dict[str, Any]],
    old_backend: str,
    new_backend: str,
) -> tuple[set[str], bool]:
    """Return cameras whose capture handles must be replaced.

    Settings submits all three rows, but changing one row must not disturb the
    other two live workers. The second return value says whether a machine-wide
    backend change requires a fresh identity scan. Per-camera source/backend
    changes use the cache built at startup; an explicit Reopen Cameras refreshes
    it.
    """
    capture_fields = ("source", "width", "height", "fps", "fourcc", "backend")
    changed: set[str] = set()
    global_backend_changed = str(old_backend).strip().lower() != str(new_backend).strip().lower()
    refresh_devices = global_backend_changed
    count = max(len(old_cameras), len(new_cameras))
    for index in range(count):
        old = old_cameras[index] if index < len(old_cameras) else {}
        new = new_cameras[index] if index < len(new_cameras) else {}
        old_label = str(old.get("label") or f"camera_{index + 1}").strip()
        new_label = str(new.get("label") or f"camera_{index + 1}").strip()
        if old_label != new_label:
            changed.update({old_label, new_label})
        old_signature = tuple(old.get(field) for field in capture_fields)
        new_signature = tuple(new.get(field) for field in capture_fields)
        if old_signature != new_signature:
            changed.add(new_label)
        # A per-camera source/backend change still reopens only that camera.
        # The startup identity cache already contains the selected devices;
        # doing a full MSMF scan here would disturb the untouched workers.
        source_changed = old.get("source") != new.get("source")
        backend_changed = old.get("backend") != new.get("backend")
        if source_changed or backend_changed:
            source = str(new.get("source", ""))
            needs_msmf_identity = (
                camera_backend(new) == cv2.CAP_MSMF
                and not source.isdigit()
                and source not in MSMF_INDEX_CACHE
            )
            refresh_devices = refresh_devices or needs_msmf_identity
    if global_backend_changed:
        changed.update(str(camera.get("label") or f"camera_{index + 1}").strip()
                       for index, camera in enumerate(new_cameras))
    return changed, refresh_devices


def apply_settings(payload: dict[str, Any]) -> list[str]:
    config.CAMERA_BACKEND = str(payload.get("backend", config.CAMERA_BACKEND)).strip() or "v4l2"
    config.OUTPUT_ROOT = str(payload.get("output_root", config.OUTPUT_ROOT)).strip() or "recordings"
    config.VIDEO_EXTENSION = str(payload.get("video_extension", config.VIDEO_EXTENSION)).strip() or ".mp4"
    config.VIDEO_CODEC = str(payload.get("video_codec", config.VIDEO_CODEC)).strip() or "mp4v"
    config.TAKE_DIGITS = int(payload.get("take_digits", config.TAKE_DIGITS) or 3)
    config.PREVIEW_JPEG_WIDTH = numeric_or_none(payload.get("preview_jpeg_width", config.PREVIEW_JPEG_WIDTH))
    config.PREVIEW_JPEG_QUALITY = int(payload.get("preview_jpeg_quality", config.PREVIEW_JPEG_QUALITY) or 85)
    config.PREVIEW_FPS = int(payload.get("preview_fps", config.PREVIEW_FPS) or 15)

    cameras = []
    for index, camera in enumerate(payload.get("cameras", []), start=1):
        cameras.append(
            {
                "label": str(camera.get("label") or f"camera_{index}").strip(),
                "display_name": str(camera.get("display_name") or f"Camera {index}").strip(),
                "source": str(camera.get("source") or index - 1).strip(),
                "folder": str(camera.get("folder") or f"camera_{index}").strip(),
                "width": numeric_or_none(camera.get("width", "")),
                "height": numeric_or_none(camera.get("height", "")),
                "fps": numeric_or_none(camera.get("fps", "")),
                "fourcc": string_or_none(camera.get("fourcc", "")),
                # None means "follow CAMERA_BACKEND", which is what every
                # camera did before this was selectable.
                "backend": string_or_none(camera.get("backend", "")),
            }
        )
    if len(cameras) != 3:
        raise ValueError("Exactly three cameras are required.")

    # Below-target modes are reported, not refused. Some rigs cannot reach the
    # target at all, and a smaller take beats no take. ENFORCE_QUALITY_FLOOR
    # puts the refusal back for a rig that must never record below spec.
    below_target = floor_warnings(cameras)
    if below_target and ENFORCE_QUALITY_FLOOR:
        raise ValueError(
            " ".join(below_target)
            + " Pick a higher mode, or set ENFORCE_QUALITY_FLOOR = False in camera_config.py."
        )
    config.CAMERAS = cameras
    write_config_file()
    return below_target + mixed_fps_warnings(cameras)


def local_config_path() -> Path:
    return PROJECT_ROOT / "camera_config_local.py"


def write_config_file() -> None:
    """Write machine-specific settings to camera_config_local.py.

    camera_config.py is committed and carries the Linux rig's camera paths, so
    the Settings page must never rewrite it -- one person saving settings on a
    laptop would otherwise break everyone else's camera mapping. Only the keys
    apply_settings() touches go here; camera_config.py keeps everything else
    and is imported first, so these names simply win.
    """
    camera_text = json.dumps(config.CAMERAS, indent=4)
    camera_text = camera_text.replace("null", "None")
    content = f'''"""
Machine-specific recording settings.

Written by the Settings page. This file is gitignored: it holds what is
particular to THIS computer and overrides the matching names in
camera_config.py. Delete it to fall back to the committed defaults.
"""

# OpenCV backend. Linux usually uses "v4l2".
# Other useful values are "auto", "dshow" for Windows, and "avfoundation" for macOS.
# This is the machine-wide default; a camera below can override it.
CAMERA_BACKEND = {config.CAMERA_BACKEND!r}

# The dataset quality floor (MIN_*/PREFERRED_*) is deliberately not written
# here. It is project policy and lives in camera_config.py so raising it
# reaches every machine. Writing it into this file would freeze whatever the
# floor happened to be the first time someone pressed Save. Set it here by
# hand only to relax the floor on a machine whose cameras cannot meet it.

# Three physical camera streams.
# Keep this order as left, middle, right so saved folders stay consistent.
#
# width/height/fps/fourcc are per-camera requests:
# - use numbers like 1280, 720, 30, 60 when you want a specific mode
# - use None when you want OpenCV/the camera to keep its default
# - fourcc options commonly include "MJPG", "YUYV", or None
#
# backend overrides CAMERA_BACKEND for that one camera. None follows the
# machine-wide setting, which is what you want unless a camera misbehaves on
# it -- the two Windows stacks differ in both which devices they expose and
# how fast they run them, so one camera sometimes needs the other one.
CAMERAS = {camera_text}

# Live preview settings. These affect browser preview only, not recorded video.
# Use None to stream preview frames at the camera's original captured size.
PREVIEW_JPEG_WIDTH = {config.PREVIEW_JPEG_WIDTH!r}
PREVIEW_JPEG_QUALITY = {config.PREVIEW_JPEG_QUALITY!r}
PREVIEW_FPS = {config.PREVIEW_FPS!r}

# Recording output settings.
# OUTPUT_ROOT can be a relative folder like "recordings" or an absolute path
# on a portable drive, for example "E:/sign-recordings" on Windows or
# "/media/naradon/DRIVE/sign-recordings" on Linux.
#
# Files are saved like:
# recordings/hello/left_angle/hello_left_angle_take_001.mp4
OUTPUT_ROOT = {config.OUTPUT_ROOT!r}
VIDEO_EXTENSION = {config.VIDEO_EXTENSION!r}
VIDEO_CODEC = {config.VIDEO_CODEC!r}
TAKE_DIGITS = {config.TAKE_DIGITS!r}
'''
    local_config_path().write_text(content, encoding="utf-8")


def stall_seconds() -> float:
    """How long a camera may deliver nothing before it counts as stalled.

    Well above the gap between frames at any rate this app will record at, and
    well below the length of a take, so a stall is a fault and never a stutter.
    """
    return max(0.2, float(getattr(config, "CAMERA_STALL_SECONDS", 1.5)))


def placeholder_jpeg(message: str) -> bytes:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(frame, message[:42], (24, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return encoded.tobytes() if ok else b""


@dataclass
class CameraWorker:
    camera: dict[str, Any]
    capture: cv2.VideoCapture
    actual: dict[str, Any]
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_event: threading.Event = field(default_factory=threading.Event)
    frame: np.ndarray | None = None
    writer: cv2.VideoWriter | None = None
    output_path: Path | None = None
    frames_written: int = 0
    writer_fps: float = 0.0
    writer_started_at: float = 0.0
    record_stop_event: threading.Event | None = None
    record_thread: threading.Thread | None = None
    observed_fps: float = 0.0
    _fps_frames: int = 0
    _fps_at: float = field(default_factory=time.time)
    last_frame_at: float = field(default_factory=time.time)
    # Longest stall seen during the take in progress, in seconds. 0.0 means the
    # cameras held up the whole way through.
    stalled_while_recording: float = 0.0
    thread: threading.Thread | None = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._read_loop, name=f"camera-{self.camera['label']}", daemon=True)
        self.thread.start()

    def _read_loop(self) -> None:
        while not self.stop_event.is_set():
            ok, frame = self.capture.read()
            delivered = ok and frame is not None
            now = time.time()
            with self.lock:
                if delivered:
                    self.frame = frame
                    self.last_frame_at = now
                    self._fps_frames += 1
                # Closed on the wall clock, not on frame arrival. A camera that
                # drops off the bus returns failed reads forever, and an fps
                # window that only advanced on success would leave the last
                # healthy figure on screen for the rest of the session --
                # making a dead camera read as a working one.
                elapsed = now - self._fps_at
                if elapsed >= 1.0:
                    self.observed_fps = self._fps_frames / elapsed
                    self._fps_frames = 0
                    self._fps_at = now
            time.sleep(0.001 if delivered else 0.02)

    def stalled_for(self) -> float:
        """Seconds since the last frame, or 0.0 while the camera is healthy."""
        with self.lock:
            gap = time.time() - self.last_frame_at
        return gap if gap >= stall_seconds() else 0.0

    def latest_frame(self) -> np.ndarray | None:
        """The newest frame, or None once it is too old to still be live.

        Returning a stale frame is what made a dead camera look like a working
        one: the preview held the last good image, and a person sitting still
        looks much like a frozen picture of a person sitting still.
        """
        with self.lock:
            if time.time() - self.last_frame_at >= stall_seconds():
                return None
            return None if self.frame is None else self.frame.copy()

    def start_recording(self, path: Path, started_at: float) -> None:
        with self.lock:
            if self.writer is not None:
                raise RuntimeError(f"{self.camera['display_name']} is already recording.")
            width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(self.capture.get(cv2.CAP_PROP_FPS))
            if fps <= 1:
                fps = float(self.camera.get("fps") or 30)
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*config.VIDEO_CODEC[:4].ljust(4)),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Could not create video file: {path}")
            self.writer = writer
            self.output_path = path
            self.frames_written = 0
            self.writer_fps = fps
            self.writer_started_at = started_at
            self.stalled_while_recording = 0.0
            self.record_stop_event = threading.Event()
            self.record_thread = threading.Thread(
                target=self._record_loop,
                args=(self.record_stop_event,),
                name=f"record-{self.camera['label']}",
                daemon=True,
            )
            self.record_thread.start()

    def _record_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            with self.lock:
                fps = self.writer_fps
                started_at = self.writer_started_at
                frames_written = self.frames_written

            now = time.time()
            if fps <= 0 or started_at <= 0:
                time.sleep(0.01)
                continue

            expected_frames = max(1, int((now - started_at) * fps))
            self._write_to_frame_count(expected_frames)

            next_due = started_at + ((frames_written + 1) / fps)
            time.sleep(max(0.001, min(0.02, next_due - time.time())))

    def _write_to_frame_count(self, expected_frames: int) -> None:
        with self.lock:
            if self.writer is None or self.frame is None:
                return
            # Keep padding even while stalled: every angle writes on one shared
            # clock, so a file that stops short would break the frame alignment
            # segment_takes.py depends on. Record how long the freeze lasted
            # instead, and let stop_recording() say so out loud -- a take that
            # is quietly a still photograph is the worst outcome here.
            gap = time.time() - self.last_frame_at
            if gap >= stall_seconds():
                self.stalled_while_recording = max(self.stalled_while_recording, gap)
            while self.frames_written < expected_frames:
                self.writer.write(self.frame)
                self.frames_written += 1

    def stop_recording(self, stopped_at: float | None = None) -> dict[str, Any] | None:
        with self.lock:
            if self.writer is None:
                return None
            stop_event = self.record_stop_event
            record_thread = self.record_thread
            fps = self.writer_fps
            started_at = self.writer_started_at

        if stop_event is not None:
            stop_event.set()
        if record_thread is not None:
            record_thread.join(timeout=1.5)

        if stopped_at is not None and fps > 0 and started_at > 0:
            expected_frames = max(1, int(round((stopped_at - started_at) * fps)))
            self._write_to_frame_count(expected_frames)

        with self.lock:
            if self.writer is None:
                return None
            writer = self.writer
            path = self.output_path
            frames = self.frames_written
            stalled = self.stalled_while_recording
            self.writer = None
            self.output_path = None
            self.frames_written = 0
            self.writer_fps = 0.0
            self.writer_started_at = 0.0
            self.record_stop_event = None
            self.record_thread = None
        writer.release()
        return {
            "path": str(path),
            "frames": frames,
            "display_name": self.camera["display_name"],
            "stalled": round(stalled, 1),
        }

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.5)
        self.stop_recording()
        with CAMERA_IO_LOCK:
            self.capture.release()


class RecorderState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.workers: list[CameraWorker] = []
        self.errors: list[str] = []
        self.recording = False
        self.reopening = False
        self.vocab = ""
        self.signer = 0
        self.take = 0
        self.started_at = 0.0
        self.reopen_lock = threading.Lock()

    def begin_reopen(self) -> None:
        with self.lock:
            if self.recording:
                raise RuntimeError("Stop recording before changing camera settings.")
            if self.reopening:
                raise RuntimeError("Camera settings are already being applied.")
            self.reopening = True
            self.errors = ["Reopening cameras..."]

    def reopen_cameras(
        self,
        already_marked: bool = False,
        changed_labels: set[str] | None = None,
        refresh_devices: bool = False,
    ) -> None:
        global MSMF_INDEX_SCAN_COMPLETE
        if not already_marked:
            self.begin_reopen()
        with self.reopen_lock:
            errors = []
            workers = []
            try:
                with self.lock:
                    current_workers = list(self.workers)
                all_labels = {str(camera.get("label")) for camera in config.CAMERAS}
                if changed_labels is None:
                    changed = all_labels | {worker.camera["label"] for worker in current_workers}
                else:
                    changed = set(changed_labels)
                closing = [worker for worker in current_workers if worker.camera["label"] in changed]
                workers = [worker for worker in current_workers if worker.camera["label"] not in changed]
                with self.lock:
                    self.workers = workers
                for worker in closing:
                    worker.close()

                if os.name == "nt" and refresh_devices:
                    # Re-read the device list once so name lookups reflect any
                    # camera that was plugged or unplugged since the last scan.
                    MSMF_INDEX_CACHE.clear()
                    MSMF_INDEX_SCAN_COMPLETE = False
                    dshow_device_names(refresh=True)
                for camera in config.CAMERAS:
                    if camera["label"] not in changed:
                        continue
                    try:
                        capture = open_capture(camera)
                        if not capture.isOpened():
                            raise RuntimeError(
                                "could not open -- another program may be using it "
                                "(a second copy of this recorder, or a video call)"
                            )
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            capture.release()
                            raise RuntimeError("opened but returned no frames")
                        worker = CameraWorker(camera=camera, capture=capture, actual=describe_capture(capture), frame=frame)
                        workers.append(worker)
                        actual = worker.actual
                        print(
                            f"Opened {camera['display_name']} at {camera['source']}: "
                            f"{actual['width']}x{actual['height']} @ {actual['fps']}fps {actual['fourcc']}",
                            flush=True,
                        )
                    except Exception as exc:
                        errors.append(f"{camera['display_name']} ({camera['source']}): {exc}")
                # Keep the canonical left/middle/right order even when only a
                # middle or right worker was replaced and appended above.
                by_label = {worker.camera["label"]: worker for worker in workers}
                workers = [
                    by_label[camera["label"]]
                    for camera in config.CAMERAS
                    if camera["label"] in by_label
                ]
                for worker in workers:
                    worker.start()
                with self.lock:
                    self.workers = workers
                    self.errors = errors
            finally:
                with self.lock:
                    self.reopening = False

    def reopen_cameras_background(
        self,
        changed_labels: set[str] | None = None,
        refresh_devices: bool = False,
    ) -> bool:
        if changed_labels is not None and not changed_labels:
            return False
        self.begin_reopen()
        thread = threading.Thread(
            target=self.reopen_cameras,
            kwargs={
                "already_marked": True,
                "changed_labels": changed_labels,
                "refresh_devices": refresh_devices,
            },
            name="camera-reopen",
            daemon=True,
        )
        thread.start()
        return True

    def close_cameras(self) -> None:
        with self.lock:
            workers = self.workers
            self.workers = []
        for worker in workers:
            worker.close()

    def worker_by_label(self, label: str) -> CameraWorker | None:
        with self.lock:
            for worker in self.workers:
                if worker.camera["label"] == label:
                    return worker
        return None

    def start_recording(self, raw_vocab: str, raw_signer: Any) -> dict[str, Any]:
        vocab_map = vocabulary_by_slug()
        slug = sanitize_vocab(raw_vocab)
        vocab_row = vocab_map.get(slug)
        if not vocab_row:
            raise ValueError("Choose a vocabulary word first.")
        # Before the cameras, not after: a take whose signer is unknown cannot
        # be filed anywhere, and the whole point of asking is that the answer
        # is part of the path.
        signer = parse_signer(raw_signer)
        with self.lock:
            if self.recording:
                raise RuntimeError("Already recording.")
            if self.reopening:
                raise RuntimeError("Wait until the cameras finish reopening.")
            workers = list(self.workers)
        if len(workers) != 3:
            raise RuntimeError("All three cameras must be open before recording.")

        # A camera producing nothing is fatal; a camera producing something
        # small is not. Quality complaints come back as warnings so the take
        # still happens -- the operator can see them and decide.
        problems = []
        warnings = []
        for worker in workers:
            name = worker.camera["display_name"]
            actual = worker.actual
            if not resolution_ok(actual.get("width"), actual.get("height")):
                (problems if ENFORCE_QUALITY_FLOOR else warnings).append(
                    f"{name} negotiated {actual.get('width')}x{actual.get('height')}, "
                    f"below the {QUALITY_FLOOR_TEXT} target"
                )
            live_fps = worker.observed_fps
            stalled = worker.stalled_for()
            if stalled:
                problems.append(
                    f"{name} has delivered nothing for {stalled:.0f}s -- check the cable, "
                    f"then use Reopen Cameras in Settings"
                )
            elif live_fps < 1:
                problems.append(f"{name} is not delivering frames (live {live_fps:.1f}fps)")
            elif live_fps < MIN_FPS * 0.8:
                (problems if ENFORCE_QUALITY_FLOOR else warnings).append(
                    f"{name} is only delivering {live_fps:.1f}fps, under the {MIN_FPS}fps target"
                )
        # Compare what the drivers negotiated, not what the config asked for:
        # start_recording() @1412 builds each VideoWriter from CAP_PROP_FPS, so
        # the negotiated rate is what decides the frame count of each file.
        warnings.extend(mixed_fps_warnings([
            {"display_name": worker.camera["display_name"], "fps": worker.actual.get("fps")}
            for worker in workers
        ]))
        if problems:
            raise RuntimeError("Cannot record: " + "; ".join(problems) + ".")

        take = next_take_number(slug, signer)
        created_paths = []
        started_at = time.time()
        try:
            for worker in workers:
                folder = take_directory(output_root(), slug, signer, worker.camera["folder"])
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / take_filename(slug, signer, worker.camera["folder"], take)
                worker.start_recording(path, started_at)
                created_paths.append(path)
        except Exception:
            for worker in workers:
                worker.stop_recording()
            # Cameras are opened left, middle, right. If a later one fails the
            # earlier VideoWriters have already created their files, and leaving
            # them behind burns a take number and shows up in Review as a take
            # with only one angle. They hold no frames, so drop them.
            for path in created_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        with self.lock:
            self.recording = True
            self.vocab = slug
            self.signer = signer
            self.take = take
            self.started_at = started_at
        sync_progress_csv()
        return {
            "vocab": slug,
            "word": vocab_row["word"],
            "vocab_id": vocab_row["vocab_id"],
            "signer": signer,
            "signer_label": signer_label(signer),
            "take": take,
            "files": [str(path) for path in created_paths],
            "warnings": warnings,
        }

    def stop_recording(self) -> dict[str, Any]:
        with self.lock:
            if not self.recording:
                raise RuntimeError("Not recording.")
            stopped_at = time.time()
            self.recording = False
            duration = stopped_at - self.started_at
            self.started_at = 0.0
            workers = list(self.workers)

        files = []
        for worker in workers:
            result = worker.stop_recording(stopped_at)
            if result is not None:
                files.append(result)
        sync_progress_csv()
        # A camera that froze part-way through leaves a file of the right length
        # holding a still image, which nothing downstream can tell from a real
        # take. Say so now, while the signer is still in the chair.
        stalled = [
            f"{item['display_name']} stopped delivering frames for {item['stalled']}s during this take -- "
            f"that stretch of {Path(item['path']).name} is a frozen frame"
            for item in files
            if item.get("stalled")
        ]
        return {"files": files, "duration": duration, "stalled": stalled}

    def status(self) -> dict[str, Any]:
        with self.lock:
            duration = time.time() - self.started_at if self.recording else 0.0
            workers = list(self.workers)
            errors = list(self.errors)
            return {
                "recording": self.recording,
                "reopening": self.reopening,
                "vocab": self.vocab,
                "signer": self.signer,
                "signer_label": signer_label(self.signer),
                "take": self.take,
                "duration": duration,
                "errors": errors,
                "cameras": [
                    {
                        "label": worker.camera["label"],
                        "display_name": worker.camera["display_name"],
                        "source": worker.camera["source"],
                        "stalled": round(worker.stalled_for(), 1),
                        "actual": {**worker.actual, "observed_fps": round(worker.observed_fps, 1)},
                    }
                    for worker in workers
                ],
            }

    def close(self) -> None:
        # A startup/settings reopen may still be building workers in its
        # background thread. Wait for that bounded operation before releasing
        # cameras so it cannot publish new workers after shutdown has finished.
        with self.reopen_lock:
            if self.recording:
                self.stop_recording()
            self.close_cameras()


STATE = RecorderState()


APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Three Webcam Recorder</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f4;
      --panel: #ffffff;
      --panel-2: #eef1ec;
      --text: #202522;
      --muted: #66736b;
      --accent: #256d4f;
      --accent-soft: #e6f1ea;
      --danger: #b42334;
      --line: #d7ddd6;
      --blue: #dce8ff;
      --ok: #2e7d4f;
      --warn: #946200;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    header { position: sticky; top: 0; z-index: 3; display: flex; gap: 8px; align-items: center; padding: 10px 12px; background: rgba(255, 255, 255, 0.96); border-bottom: 1px solid var(--line); box-shadow: 0 1px 8px rgba(32, 37, 34, .06); }
    nav { display: flex; gap: 8px; }
    main { max-width: 1880px; margin: 0 auto; padding: 12px; }
    button, input, select { height: 40px; border: 1px solid var(--line); border-radius: 6px; font: inherit; }
    input, select { min-width: 0; padding: 0 10px; color: var(--text); background: #fff; }
    button { padding: 0 14px; color: var(--text); background: var(--panel-2); font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .45; cursor: not-allowed; }
    button.danger { color: #fff; background: var(--danger); border-color: #c94b5b; }
    button.success { color: #fff; background: var(--ok); border-color: #246c43; }
    .tab.active { color: #fff; background: var(--accent); border-color: var(--accent); }
    #recordBtn { color: #fff; background: var(--danger); border-color: #c94b5b; }
    #stopBtn { color: #17324d; background: var(--blue); border-color: #bdd2f8; }
    .app-title { margin-left: auto; color: var(--muted); font-size: 14px; text-align: right; }
    .toolbar { display: grid; grid-template-columns: minmax(240px, 1fr) auto minmax(120px, 170px) auto auto auto; gap: 10px; margin-bottom: 12px; }
    .record-status { display: grid; grid-template-columns: minmax(180px, 1fr) auto auto auto; gap: 12px; align-items: center; margin-bottom: 12px; }
    .record-status strong { font-size: 18px; }
    .timer { font-variant-numeric: tabular-nums; font-size: 24px; font-weight: 800; color: var(--danger); }
    .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; align-items: start; }
    .camera, .panel { overflow: hidden; border: 1px solid var(--line); border-radius: 8px; background: #fff; }
    .panel { padding: 12px; background: var(--panel); }
    .camera-title { display: grid; gap: 3px; padding: 8px 10px; color: var(--muted); background: var(--panel); font-size: 13px; }
    .camera-title strong { color: var(--text); font-size: 15px; }
    .camera img, video { display: block; width: 100%; background: #000; }
    .recording-dot { display: inline-block; width: 10px; height: 10px; margin-right: 8px; border-radius: 999px; background: var(--danger); visibility: hidden; }
    body.recording .recording-dot { visibility: visible; }
    .settings-grid { display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 10px; align-items: end; }
    .settings-grid label { display: grid; gap: 4px; color: var(--muted); font-size: 12px; }
    .settings-grid input, .settings-grid select { width: 100%; }
    .camera-settings { margin-top: 12px; padding: 12px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfa; }
    .camera-settings h3 { margin: 0 0 10px; font-size: 16px; }
    .mode-summary { color: var(--muted); font-size: 13px; line-height: 1.35; }
    .device-list { display: grid; gap: 8px; margin: 12px 0; }
    .device-row { display: grid; grid-template-columns: minmax(180px, 1fr) auto; gap: 10px; padding: 10px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfa; }
    .device-row.blocked { border-color: #edd1d5; background: #fff7f8; }
    .device-row code { color: var(--accent); }
    .review-layout { display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 14px; align-items: start; }
    .review-sidebar { position: sticky; top: 66px; }
    .review-main { display: grid; gap: 12px; min-width: 0; }
    .review-header { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: center; padding: 12px; border: 1px solid var(--line); border-radius: 8px; background: #fff; }
    .review-title { font-size: 26px; font-weight: 850; line-height: 1.1; }
    .review-meta { margin-top: 4px; color: var(--muted); font-size: 14px; }
    .filter-bar { display: grid; gap: 8px; margin-bottom: 10px; }
    .filter-buttons { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .filter-buttons button { min-width: 0; padding: 0 8px; font-size: 13px; }
    .filter-buttons button.active { color: #fff; background: var(--accent); border-color: var(--accent); }
    .word-list { display: grid; gap: 6px; max-height: calc(100vh - 125px); overflow: auto; }
    .word-list button { width: 100%; text-align: left; font-weight: 650; background: #fff; }
    .word-list button.active { color: #fff; background: var(--accent); border-color: var(--accent); }
    .review-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px; border: 1px solid var(--line); border-radius: 8px; background: #fff; }
    .review-controls select { width: min(220px, 100%); }
    .review-controls .spacer { flex: 1 1 auto; min-width: 12px; }
    .videos { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
    .video-title { padding: 8px 10px; color: var(--muted); background: var(--panel); font-size: 14px; border: 1px solid var(--line); border-bottom: 0; border-radius: 8px 8px 0 0; }
    .review-empty { display: grid; grid-column: 1 / -1; min-height: 360px; place-items: center; padding: 24px; border: 1px dashed var(--line); border-radius: 8px; color: var(--muted); background: #fff; text-align: center; }
    .file-list { display: grid; gap: 8px; }
    .status-pill { display: inline-flex; align-items: center; height: 24px; padding: 0 8px; border-radius: 999px; border: 1px solid var(--line); font-size: 12px; color: var(--muted); background: #fff; }
    .status-pill.recorded { color: var(--ok); background: #eaf5ee; border-color: #b9dcc7; }
    .status-pill.incomplete { color: var(--warn); background: #fff5d6; border-color: #f0d787; }
    .hint, .errors { color: var(--muted); font-size: 14px; }
    .errors { color: var(--danger); margin-bottom: 12px; }
    /* Action failures live here instead of in the status line, which the
       twice-a-second status poll overwrites before it can be read. */
    .action-error { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: start; margin-bottom: 12px; padding: 12px; border: 1px solid #edd1d5; border-radius: 8px; background: #fff7f8; }
    .action-error strong { display: block; margin-bottom: 4px; color: var(--danger); font-size: 15px; }
    .action-error .detail { color: var(--text); font-size: 14px; line-height: 1.4; overflow-wrap: anywhere; user-select: text; }
    .action-error .when { margin-top: 4px; color: var(--muted); font-size: 12px; }
    /* Quality warnings get their own banner: the settings saved and the take
       started, so they must not be dressed up as failures. */
    .action-notice { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: start; margin-bottom: 12px; padding: 12px; border: 1px solid #f0d787; border-radius: 8px; background: #fff8e2; }
    .action-notice strong { display: block; margin-bottom: 4px; color: #8a6100; font-size: 15px; }
    .action-notice ul { margin: 0; padding-left: 18px; color: var(--text); font-size: 14px; line-height: 1.45; overflow-wrap: anywhere; user-select: text; }
    .action-notice .when { margin-top: 4px; color: var(--muted); font-size: 12px; }
    /* Save follows the viewport instead of hiding below three camera panels.
       It sits outside .panel on purpose: .panel sets overflow:hidden, which
       makes it a scrollport and would pin a sticky child in place. */
    .settings-actions { position: sticky; bottom: 12px; z-index: 5; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-top: 12px; padding: 12px; border: 1px solid var(--line); border-radius: 8px; background: rgba(255, 255, 255, .96); box-shadow: 0 4px 18px rgba(32, 37, 34, .12); }
    .settings-actions button { min-width: 200px; }
    .hidden { display: none; }
    @media (max-width: 860px) {
      header, .toolbar, .review-controls { grid-template-columns: 1fr 1fr; flex-wrap: wrap; }
      .app-title { width: 100%; margin-left: 0; text-align: left; }
      .review-sidebar { position: static; }
      .grid, .settings-grid, .device-row, .review-layout, .videos { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <nav>
      <button class="tab active" data-page="record">Record</button>
      <button class="tab" data-page="review">Review</button>
      <button class="tab" data-page="settings">Settings</button>
    </nav>
    <div class="app-title">Three Webcam Recorder</div>
  </header>

  <main>
    <div id="actionError" class="action-error hidden">
      <div id="actionErrorText"></div>
      <button id="actionErrorClose">Dismiss</button>
    </div>

    <div id="actionNotice" class="action-notice hidden">
      <div id="actionNoticeText"></div>
      <button id="actionNoticeClose">Dismiss</button>
    </div>

    <section id="recordPage">
      <div id="errors" class="errors hidden"></div>
      <div id="progressSummary" class="panel hint" style="margin-bottom:12px;"></div>
      <div class="toolbar">
        <select id="wordSelect"></select>
        <span id="selectedWordStatus" class="status-pill">not recorded</span>
        <select id="signerSelect" title="Who is signing. Every take is filed under this ID."></select>
        <button id="addSignerBtn" title="Register another signer ID">+ Signer</button>
        <button id="recordBtn">Record</button>
        <button id="stopBtn" disabled>Stop</button>
      </div>
      <div id="recordStatus" class="panel record-status">
        <div><span class="recording-dot"></span><strong id="recordStatusText">Ready</strong><div id="recordStatusDetail" class="hint">Choose a signer and a word, then press Record.</div></div>
        <div class="timer" id="recordTimer">00:00.0</div>
        <span id="recordSignerPill" class="status-pill">signer -</span>
        <span id="recordTakePill" class="status-pill">take -</span>
      </div>
      <div id="cameras" class="grid"></div>
    </section>

    <section id="reviewPage" class="hidden">
      <div class="review-layout">
        <aside class="panel review-sidebar">
          <div class="filter-bar">
            <input id="reviewSearch" list="wordSuggestions" autocomplete="off" placeholder="Search word or VOCAB ID">
            <datalist id="wordSuggestions"></datalist>
            <select id="signerFilter" title="Count and show takes from one signer only"></select>
            <div class="filter-buttons">
              <button data-filter="all" class="active">All</button>
              <button data-filter="not_recorded">Not Recorded</button>
              <button data-filter="recorded">Recorded</button>
              <button data-filter="incomplete">Incomplete</button>
            </div>
            <button id="refreshLibraryBtn">Refresh Words</button>
          </div>
          <div id="wordList" class="word-list"></div>
        </aside>
        <div class="review-main">
          <div class="review-header">
            <div>
              <div id="reviewWordTitle" class="review-title">Choose a word</div>
              <div id="reviewWordMeta" class="review-meta"></div>
            </div>
            <span id="reviewWordStatus" class="status-pill">not recorded</span>
          </div>
          <div id="reviewControls" class="review-controls hidden">
            <select id="takeSelect"></select>
            <button id="playAllBtn">Play All</button>
            <button id="restartAllBtn">Restart</button>
            <span class="spacer"></span>
            <button id="rejectTakeBtn" class="danger" title="Move this take to the garbage folder. The files are kept.">Reject Take</button>
          </div>
          <div id="reviewStatus" class="hint"></div>
          <div id="reviewVideos" class="videos"></div>
        </div>
      </div>
    </section>

    <section id="settingsPage" class="hidden">
      <div class="panel">
        <div class="settings-grid">
          <label>Backend <select id="backend"><option>v4l2</option><option>auto</option><option>dshow</option><option>msmf</option><option>avfoundation</option></select></label>
          <label>Frame Rate (all angles) <select id="frameRate"></select></label>
          <label>Output Folder <input id="outputRoot"></label>
          <label>Video Ext <input id="videoExtension"></label>
          <label>Video Codec <input id="videoCodec"></label>
          <label>Preview Width <input id="previewWidth" type="number" placeholder="original"></label>
          <label>Preview FPS <input id="previewFps" type="number"></label>
          <label>JPEG Quality <input id="jpegQuality" type="number"></label>
          <label>Take Digits <input id="takeDigits" type="number"></label>
        </div>
        <div id="frameRateNote" class="hint" style="margin-top:8px;"></div>
        <div id="detectedDevices" class="device-list"></div>
        <div id="cameraSettings"></div>
      </div>
      <div class="settings-actions">
        <button id="saveSettingsBtn" class="success">Save Settings</button>
        <button id="releaseCamerasBtn" title="Let another program use the cameras without quitting">Release Cameras</button>
        <button id="reopenCamerasBtn" title="Take the cameras back">Reopen Cameras</button>
        <span id="settingsStatus" class="hint"></span>
      </div>
    </section>
  </main>

  <script>
    let settings = null;
    let library = [];
    let signers = [];

    const pages = {
      record: document.getElementById("recordPage"),
      review: document.getElementById("reviewPage"),
      settings: document.getElementById("settingsPage"),
    };
    const recordStatusText = document.getElementById("recordStatusText");
    const recordStatusDetail = document.getElementById("recordStatusDetail");
    const recordTimer = document.getElementById("recordTimer");
    const recordTakePill = document.getElementById("recordTakePill");
    const recordSignerPill = document.getElementById("recordSignerPill");
    const signerSelect = document.getElementById("signerSelect");
    const signerFilter = document.getElementById("signerFilter");
    const errorsEl = document.getElementById("errors");
    const camerasEl = document.getElementById("cameras");
    const wordSelect = document.getElementById("wordSelect");
    const selectedWordStatus = document.getElementById("selectedWordStatus");
    const progressSummary = document.getElementById("progressSummary");
    const recordBtn = document.getElementById("recordBtn");
    const stopBtn = document.getElementById("stopBtn");
    const reviewVideos = document.getElementById("reviewVideos");
    const reviewControls = document.getElementById("reviewControls");
    const reviewWordTitle = document.getElementById("reviewWordTitle");
    const reviewWordMeta = document.getElementById("reviewWordMeta");
    const reviewWordStatus = document.getElementById("reviewWordStatus");
    const wordList = document.getElementById("wordList");
    const reviewSearch = document.getElementById("reviewSearch");
    const wordSuggestions = document.getElementById("wordSuggestions");
    const takeSelect = document.getElementById("takeSelect");
    const reviewStatus = document.getElementById("reviewStatus");
    let cameraSignature = "";
    let selectedWord = "";
    let activeFilter = "all";
    let lastStatus = null;
    let activePage = "record";
    // Sessions are long and one signer records many words in a row, so the
    // choice outlives a reload rather than resetting to whoever is first.
    let selectedSigner = localStorage.getItem("signerId") || "";
    let signerScope = "";

    async function getJson(url) {
      const response = await fetch(url);
      const payload = await response.json();
      if (!response.ok || payload.ok === false) throw new Error(payload.error || response.statusText);
      return payload;
    }

    async function postJson(url, body = {}) {
      const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
      const payload = await response.json();
      if (!response.ok || payload.ok === false) throw new Error(payload.error || response.statusText);
      return payload;
    }

    function escapeAttr(value) {
      return String(value ?? "").replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
    }

    function deviceByPath(path) {
      return settings.devices.find(device => device.source === path || device.path === path) || null;
    }

    // Per-camera backend override. "" means follow the machine-wide Backend
    // above, which is the right answer until one camera misbehaves on it.
    const BACKEND_CHOICES = [
      ["", "Default (use machine setting)"],
      ["v4l2", "v4l2 (Linux)"],
      ["dshow", "dshow (Windows)"],
      ["msmf", "msmf (Windows)"],
      ["avfoundation", "avfoundation (macOS)"],
      ["auto", "auto"],
    ];

    function backendOptions(current) {
      const value = String(current ?? "");
      return BACKEND_CHOICES.map(([name, label]) =>
        `<option value="${escapeAttr(name)}" ${name === value ? "selected" : ""}>${escapeAttr(label)}</option>`
      ).join("");
    }

    const DEFAULT_LIMITS = {min_width: 1280, min_height: 720, min_fps: 24, text: "1280x720 @ 24fps"};

    function limits() {
      return settings?.limits || DEFAULT_LIMITS;
    }

    function modeOptions(device) {
      if (!device) return [];
      const {min_width, min_height, min_fps, enforce} = limits();
      const options = [];
      for (const mode of device.modes || []) {
        const sizeOk = Number(mode.width) >= min_width && Number(mode.height) >= min_height;
        const rates = mode.fps_values?.length ? mode.fps_values : [""];
        for (const fps of rates) {
          const meets = sizeOk && (fps === "" || Number(fps) >= min_fps);
          // Below-target modes stay in the list unless the floor is enforced.
          // Hiding them is what made a camera that cannot reach the target
          // impossible to configure at all.
          if (enforce && !meets) continue;
          options.push({
            // Must match currentModeKey's `?? ""`, or a null fourcc stringifies
            // to "null" and no stored mode ever matches its own option.
            key: `${mode.fourcc ?? ""}|${mode.width}|${mode.height}|${fps}`,
            // fourcc is null wherever the backend will not let us choose one.
            label: `${mode.width}x${mode.height}${fps ? ` @ ${fps}fps` : ""}`
              + (mode.fourcc ? ` ${mode.fourcc}` : "")
              + (meets ? "" : " - below target"),
            meets,
            fourcc: mode.fourcc,
            width: mode.width,
            height: mode.height,
            fps,
          });
        }
      }
      // Stable sort, so the modes that clear the target float to the top of the
      // dropdown while everything keeps its original order within each group.
      options.sort((a, b) => (b.meets ? 1 : 0) - (a.meets ? 1 : 0));
      return options;
    }

    function currentModeKey(camera) {
      return `${camera.fourcc ?? ""}|${camera.width ?? ""}|${camera.height ?? ""}|${camera.fps ?? ""}`;
    }

    function modeFromKey(key) {
      const [fourcc, width, height, fps] = String(key || "").split("|");
      return {fourcc, width, height, fps};
    }

    function renderDetectedDevices() {
      const holder = document.getElementById("detectedDevices");
      holder.innerHTML = "";
      for (const device of settings.devices) {
        const count = (device.modes || []).length;
        const topModes = (device.modes || []).slice(0, 4).map(mode => {
          const fps = mode.fps_values?.length ? ` up to ${Math.max(...mode.fps_values)}fps` : "";
          return `${mode.width}x${mode.height}${fps} ${mode.fourcc}`;
        }).join(" | ");
        const div = document.createElement("div");
        div.className = "device-row";
        div.classList.toggle("blocked", !device.recordable);
        const source = device.source || device.path;
        const state = device.recordable ? `${device.kind || "Color camera"} | ${device.stable ? "stable USB path" : "index can change after reconnect"}` : `Not for RGB recording | ${device.kind || "unknown stream"}`;
        div.innerHTML = `<div><strong>${escapeAttr(device.name)}</strong><div class="mode-summary">${escapeAttr(topModes || "No capture modes reported")}</div><div class="hint">${escapeAttr(state)}${device.warning ? ` | ${escapeAttr(device.warning)}` : ""}</div></div><code>${escapeAttr(source)}</code>`;
        holder.append(div);
      }
    }

    function unloadReviewVideos(clear = false) {
      reviewVideos.querySelectorAll("video").forEach(video => {
        video.pause();
        video.removeAttribute("src");
        video.load();
      });
      if (clear) {
        reviewVideos.innerHTML = "";
        reviewStatus.textContent = "";
      }
    }

    function showPage(name) {
      const leavingReview = activePage === "review" && name !== "review";
      activePage = name;
      if (leavingReview) unloadReviewVideos(true);
      Object.entries(pages).forEach(([key, page]) => page.classList.toggle("hidden", key !== name));
      document.querySelectorAll(".tab").forEach(button => button.classList.toggle("active", button.dataset.page === name));
      if (name === "review") loadLibrary().catch(reportFailure("Could not load the word list"));
      if (name === "settings") loadSettings().catch(reportFailure("Could not load settings"));
    }

    document.querySelectorAll(".tab").forEach(button => button.addEventListener("click", () => showPage(button.dataset.page)));

    function renderCameras(status) {
      const byLabel = new Map(status.cameras.map(camera => [camera.label, camera]));
      const nextSignature = settings.cameras.map(camera => `${camera.label}:${camera.source}`).join("|");
      if (cameraSignature !== nextSignature) {
        cameraSignature = nextSignature;
        camerasEl.innerHTML = "";
        for (const camera of settings.cameras) {
          const section = document.createElement("section");
          section.className = "camera";
          section.dataset.label = camera.label;

          const title = document.createElement("div");
          title.className = "camera-title";
          title.innerHTML = `<strong></strong><span class="camera-source"></span><span class="camera-actual"></span>`;

          const image = document.createElement("img");
          image.src = `/stream?label=${encodeURIComponent(camera.label)}`;
          image.alt = camera.display_name;

          section.append(title, image);
          camerasEl.append(section);
        }
      }

      for (const camera of settings.cameras) {
        const live = byLabel.get(camera.label);
        const section = camerasEl.querySelector(`[data-label="${CSS.escape(camera.label)}"]`);
        if (!section) continue;
        const actual = live?.actual ? `${live.actual.width}x${live.actual.height} @ ${live.actual.fps}fps ${live.actual.fourcc} | live ${live.actual.observed_fps || 0}fps` : "not open";
        section.querySelector("strong").textContent = camera.display_name;
        section.querySelector(".camera-source").textContent = camera.source;
        const line = section.querySelector(".camera-actual");
        // A stalled camera has to shout. Its numbers still look plausible --
        // they are simply the last ones it reported before going quiet.
        line.textContent = live?.stalled
          ? `NO FRAMES FOR ${live.stalled}s - check this camera` : actual;
        line.style.color = live?.stalled ? "var(--danger)" : "";
        line.style.fontWeight = live?.stalled ? "800" : "";
      }
    }

    function setRecording(recording, reopening = false) {
      document.body.classList.toggle("recording", recording);
      recordBtn.disabled = recording || reopening || !selectedSigner;
      stopBtn.disabled = !recording;
      wordSelect.disabled = recording || reopening;
      signerSelect.disabled = recording || reopening;
    }

    function formatDuration(seconds) {
      const safe = Math.max(0, Number(seconds) || 0);
      const minutes = Math.floor(safe / 60);
      const wholeSeconds = Math.floor(safe % 60);
      const tenths = Math.floor((safe - Math.floor(safe)) * 10);
      return `${String(minutes).padStart(2, "0")}:${String(wholeSeconds).padStart(2, "0")}.${tenths}`;
    }

    function selectedLibraryItem() {
      return library.find(item => item.slug === selectedWord) || null;
    }

    function signerName(id) {
      return signers.find(signer => String(signer.id) === String(id))?.label || `signer ${id}`;
    }

    // Takes belonging to one signer, or all of them when no signer is given.
    // Takes recorded before signers existed carry no ID and only ever show up
    // in the unscoped view.
    function takesFor(item, signer) {
      const takes = item?.takes || [];
      return signer ? takes.filter(take => String(take.signer || "") === String(signer)) : takes;
    }

    function renderSignerControls() {
      const options = signers.map(signer =>
        `<option value="${escapeAttr(signer.id)}">${escapeAttr(signer.label)}</option>`).join("");
      if (!signers.some(signer => String(signer.id) === String(selectedSigner))) selectedSigner = "";
      // No silent default: a take filed under the wrong signer is expensive to
      // find again, so the first choice on a machine is made by hand. It is
      // remembered afterwards, and the placeholder does not come back.
      signerSelect.innerHTML = (selectedSigner ? "" : `<option value="">choose a signer</option>`) + options;
      signerSelect.value = selectedSigner;
      localStorage.setItem("signerId", selectedSigner);

      signerFilter.innerHTML = `<option value="">All signers</option>` + options;
      // A scope pointing at a signer the server no longer lists would filter
      // every word out of the sidebar with nothing on screen to explain it.
      if (signers.some(signer => String(signer.id) === String(signerScope))) {
        signerFilter.value = String(signerScope);
      } else {
        signerScope = "";
      }
      recordSignerPill.textContent = selectedSigner ? signerName(selectedSigner) : "signer -";
    }

    function updateRecordStatus(status = lastStatus) {
      const item = selectedLibraryItem();
      const mine = takesFor(item, selectedSigner).length;
      if (status?.reopening) {
        recordStatusText.textContent = "Reopening cameras";
        recordStatusDetail.textContent = "Settings were saved. Camera previews will return when the devices are ready.";
        recordTimer.textContent = "00:00.0";
        recordTakePill.textContent = "please wait";
      } else if (status?.recording) {
        const label = item?.word || status.vocab || "selected word";
        recordStatusText.textContent = `Recording ${label}`;
        recordStatusDetail.textContent = `${item ? `${item.sequence}. ${item.vocab_id}` : status.vocab} · ${status.signer_label}`;
        recordTimer.textContent = formatDuration(status.duration);
        recordTakePill.textContent = `take ${String(status.take).padStart(3, "0")}`;
        recordSignerPill.textContent = status.signer_label;
      } else {
        recordStatusText.textContent = selectedSigner ? "Ready" : "Choose a signer";
        recordStatusDetail.textContent = !selectedSigner
          ? "Every take is filed under a signer ID, so one has to be chosen before recording."
          : (item
            ? `${item.sequence}. ${item.word} · ${item.vocab_id} · ${mine} take(s) by this signer, ${item.takes.length} in total`
            : "Choose a word and press Record.");
        recordTimer.textContent = "00:00.0";
        // Count, not "next take": rejected numbers are never reused, so the
        // next one is not always one past the last.
        recordTakePill.textContent = mine ? `${mine} take(s)` : "take -";
        recordSignerPill.textContent = selectedSigner ? signerName(selectedSigner) : "signer -";
      }
    }

    const actionError = document.getElementById("actionError");
    const actionErrorText = document.getElementById("actionErrorText");

    function showActionError(title, message) {
      actionErrorText.innerHTML =
        `<strong>${escapeAttr(title)}</strong>` +
        `<div class="detail">${escapeAttr(message || "No details were returned.")}</div>` +
        `<div class="when">${escapeAttr(new Date().toLocaleTimeString())}</div>`;
      actionError.classList.remove("hidden");
      actionError.scrollIntoView({block: "nearest"});
    }

    function clearActionError() {
      actionError.classList.add("hidden");
      actionErrorText.textContent = "";
    }

    document.getElementById("actionErrorClose").addEventListener("click", clearActionError);

    function reportFailure(title) {
      return (error) => showActionError(title, error && error.message);
    }

    const actionNotice = document.getElementById("actionNotice");
    const actionNoticeText = document.getElementById("actionNoticeText");

    // No scrollIntoView here, unlike showActionError: a warning is not urgent
    // enough to move the page out from under whatever is being read.
    function showActionNotice(title, messages) {
      const lines = (messages || []).filter(Boolean);
      if (!lines.length) {
        clearActionNotice();
        return;
      }
      actionNoticeText.innerHTML =
        `<strong>${escapeAttr(title)}</strong>` +
        `<ul>${lines.map(line => `<li>${escapeAttr(line)}</li>`).join("")}</ul>` +
        `<div class="when">${escapeAttr(new Date().toLocaleTimeString())}</div>`;
      actionNotice.classList.remove("hidden");
    }

    function clearActionNotice() {
      actionNotice.classList.add("hidden");
      actionNoticeText.textContent = "";
    }

    document.getElementById("actionNoticeClose").addEventListener("click", clearActionNotice);

    recordBtn.addEventListener("click", async () => {
      try {
        const payload = await postJson("/api/start", {vocab: wordSelect.value, signer: selectedSigner});
        clearActionError();
        showActionNotice("Recording started, with warnings", payload.warnings);
        setRecording(true);
        recordStatusText.textContent = `Recording ${payload.word}`;
        recordStatusDetail.textContent = `${payload.vocab_id} · ${payload.signer_label}`;
        recordTakePill.textContent = `take ${String(payload.take).padStart(3, "0")}`;
        recordSignerPill.textContent = payload.signer_label;
      } catch (error) {
        showActionError("Could not start recording", error.message);
      }
    });

    signerSelect.addEventListener("change", () => {
      selectedSigner = signerSelect.value;
      localStorage.setItem("signerId", selectedSigner);
      // Rebuild rather than just re-read: choosing a signer retires the
      // placeholder option, which must not be reachable again.
      renderSignerControls();
      renderRecordWordSelect();
      renderProgressSummary();
      updateRecordStatus();
      setRecording(Boolean(lastStatus?.recording), Boolean(lastStatus?.reopening));
    });

    document.getElementById("addSignerBtn").addEventListener("click", async () => {
      const answer = prompt("New signer ID (a whole number). Leave blank for the next free one.");
      if (answer === null) return;
      try {
        const payload = await postJson("/api/signers", {signer: answer.trim()});
        clearActionError();
        signers = payload.signers;
        selectedSigner = String(payload.signer);
        renderSignerControls();
        renderRecordWordSelect();
        renderProgressSummary();
        updateRecordStatus();
        setRecording(Boolean(lastStatus?.recording), Boolean(lastStatus?.reopening));
      } catch (error) {
        showActionError("Could not add that signer", error.message);
      }
    });

    stopBtn.addEventListener("click", async () => {
      try {
        const payload = await postJson("/api/stop");
        setRecording(false);
        recordStatusText.textContent = `Saved ${payload.files.length} files`;
        // A frozen angle is not a warning: the take is unusable and the signer
        // is still in the room, so it goes in the red banner and stays there.
        if (payload.stalled?.length) {
          showActionError("Re-record this take", payload.stalled.join(" | "));
        } else {
          clearActionError();
        }
        loadLibrary().catch(reportFailure("Could not refresh the word list"));
      } catch (error) {
        showActionError("Could not stop recording", error.message);
      }
    });

    async function refreshStatus() {
      try {
        const status = await getJson("/api/status");
        lastStatus = status;
        setRecording(status.recording, status.reopening);
        const visibleErrors = status.reopening ? status.errors.filter(error => error !== "Reopening cameras...") : status.errors;
        errorsEl.classList.toggle("hidden", visibleErrors.length === 0);
        errorsEl.innerHTML = visibleErrors.map(error => `<div>${error}</div>`).join("");
        const settingsStatus = document.getElementById("settingsStatus");
        if (activePage === "settings" && settingsStatus.textContent.includes("Reopening")) {
          settingsStatus.textContent = status.reopening ? "Saved. Reopening cameras..." : (status.errors.length ? "Saved. Some cameras need attention." : "Saved. Cameras ready.");
        }
        updateRecordStatus(status);
        renderCameras(status);
      } catch (_) {
        recordStatusText.textContent = "Disconnected";
      }
    }

    // Every angle has to record at one frame rate. segment_takes.py finds the
    // repetition boundaries on a single angle and applies them to the other two
    // by frame number, so a 30fps angle beside a 15fps angle produces clips that
    // do not line up. Rather than warn about it after the fact, the mode pickers
    // are driven from one shared rate and can only choose a resolution.
    let cameraRows = [];
    let sharedFps = "";

    function selectedDevices() {
      return [...document.querySelectorAll('.camera-settings [data-field="source"]')]
        .map(select => deviceByPath(select.value));
    }

    function commonRates() {
      const devices = selectedDevices();
      if (!devices.length || devices.some(device => !device)) return [];
      const sets = devices.map(device =>
        new Set((device.modes || []).flatMap(mode => mode.fps_values || []).map(Number)));
      return [...sets[0]].filter(rate => sets.every(set => set.has(rate))).sort((a, b) => b - a);
    }

    function syncFrameRate(options = {}) {
      const select = document.getElementById("frameRate");
      const note = document.getElementById("frameRateNote");
      const rates = commonRates();

      if (options.cameras) {
        // Adopt the saved rate only when all three already agree on it.
        const configured = [...new Set(options.cameras.map(camera => Number(camera.fps)).filter(Boolean))];
        sharedFps = configured.length === 1 ? String(configured[0]) : "";
      }

      if (!rates.length) {
        sharedFps = "";
        select.innerHTML = `<option value="">no shared rate</option>`;
        select.disabled = true;
        note.textContent = selectedDevices().some(device => !device)
          ? "Pick a device for all three angles to choose a shared frame rate."
          : "These cameras report no frame rate in common, so each angle keeps its own. "
            + "Repetition cuts will not line up until they match.";
      } else {
        if (!rates.some(rate => String(rate) === sharedFps)) {
          const target = limits().min_fps;
          sharedFps = String(rates.find(rate => rate >= target) ?? rates[0]);
        }
        select.disabled = false;
        select.innerHTML = rates.map(rate =>
          `<option value="${rate}" ${String(rate) === sharedFps ? "selected" : ""}>`
          + `${rate} fps${rate >= limits().min_fps ? "" : " - below target"}</option>`
        ).join("");
        note.textContent = `All three angles will record at ${sharedFps}fps. `
          + `Each Camera Mode below now chooses resolution only.`;
      }
      cameraRows.forEach(entry => entry.rebuild());
    }

    async function loadSettings() {
      settings = await getJson("/api/settings");
      document.getElementById("backend").value = settings.backend;
      document.getElementById("outputRoot").value = settings.output_root;
      document.getElementById("videoExtension").value = settings.video_extension;
      document.getElementById("videoCodec").value = settings.video_codec;
      document.getElementById("previewWidth").value = settings.preview_jpeg_width ?? "";
      document.getElementById("previewFps").value = settings.preview_fps;
      document.getElementById("jpegQuality").value = settings.preview_jpeg_quality;
      document.getElementById("takeDigits").value = settings.take_digits;
      renderDetectedDevices();

      const holder = document.getElementById("cameraSettings");
      holder.innerHTML = "";
      cameraRows = [];
      settings.cameras.forEach((camera, index) => {
        const div = document.createElement("div");
        div.className = "camera-settings";
        div.dataset.index = index;
        const devices = settings.devices.map(device => {
          const source = device.source || device.path;
          const selected = device.source === camera.source || device.path === camera.source;
          const disabled = !device.recordable && !selected ? "disabled" : "";
          const shown = /^\d+$/.test(String(source)) ? `index ${source}` : `index ${device.path} now`;
          const label = `${device.recordable ? "" : "Not RGB - "}${device.name} | ${device.kind || "Camera"} (${shown})`;
          return `<option value="${escapeAttr(source)}" ${selected ? "selected" : ""} ${disabled}>${escapeAttr(label)}</option>`;
        }).join("");
        div.innerHTML = `
          <h3>${escapeAttr(camera.display_name || camera.label)}</h3>
          <div class="settings-grid">
            <label>Dataset Role <input data-field="label" value="${escapeAttr(camera.label ?? "")}" readonly></label>
            <label>Display Name <input data-field="display_name" value="${escapeAttr(camera.display_name ?? "")}"></label>
            <label>Folder <input data-field="folder" value="${escapeAttr(camera.folder ?? "")}"></label>
            <label>Device <select data-field="source">${devices}</select></label>
            <label>Camera Mode <select data-role="mode"></select></label>
            <label>Backend <select data-field="backend">${backendOptions(camera.backend)}</select></label>
            <input data-field="width" type="hidden" value="${camera.width ?? ""}">
            <input data-field="height" type="hidden" value="${camera.height ?? ""}">
            <input data-field="fps" type="hidden" value="${camera.fps ?? ""}">
            <input data-field="fourcc" type="hidden" value="${escapeAttr(camera.fourcc ?? "")}">
          </div>
          <div class="mode-summary" data-role="summary"></div>
        `;
        holder.append(div);
        setupCameraSettings(div, camera);
      });
      syncFrameRate({cameras: settings.cameras});
    }

    document.getElementById("releaseCamerasBtn").addEventListener("click", async () => {
      const label = document.getElementById("settingsStatus");
      try {
        await postJson("/api/release_cameras");
        clearActionError();
        label.textContent = "Cameras released. Another program can use them now.";
        await refreshStatus();
      } catch (error) {
        showActionError("Could not release the cameras", error.message);
      }
    });

    document.getElementById("reopenCamerasBtn").addEventListener("click", async () => {
      const label = document.getElementById("settingsStatus");
      try {
        await postJson("/api/reopen_cameras");
        clearActionError();
        label.textContent = "Reopening cameras...";
        await refreshStatus();
      } catch (error) {
        showActionError("Could not reopen the cameras", error.message);
      }
    });

    document.getElementById("frameRate").addEventListener("change", (event) => {
      sharedFps = event.target.value;
      syncFrameRate();
    });

    function setupCameraSettings(row, camera) {
      const sourceSelect = row.querySelector('[data-field="source"]');
      const modeSelect = row.querySelector('[data-role="mode"]');
      const summary = row.querySelector('[data-role="summary"]');

      function rebuildModes() {
        const device = deviceByPath(sourceSelect.value);
        // Only modes at the shared rate, so picking a mode cannot desync the
        // angles. Without a shared rate (mismatched cameras) everything shows.
        const every = modeOptions(device);
        const options = sharedFps
          ? every.filter(option => String(option.fps) === sharedFps)
          : every;
        const saved = {
          fourcc: row.querySelector('[data-field="fourcc"]').value,
          width: row.querySelector('[data-field="width"]').value,
          height: row.querySelector('[data-field="height"]').value,
          fps: row.querySelector('[data-field="fps"]').value,
        };
        // Match on resolution and rate when the exact key misses. A config
        // saved before the format column disappeared still says "MJPG", and on
        // DirectShow that is not a real difference -- treating it as one would
        // make every stored mode look unavailable and silently snap the camera
        // to something else the next time anyone opened Settings.
        const exact = options.find(option => option.key === currentModeKey(saved));
        const match = exact || options.find(option =>
          String(option.width) === String(saved.width)
          && String(option.height) === String(saved.height)
          && String(option.fps) === String(saved.fps));
        // No "camera default" option on purpose: the driver default can be far
        // below the dataset target (the RealSense defaults to 640x480).
        const hasCurrent = Boolean(match);
        const recommended = device?.recommended || null;
        const recommendedKey = recommended
          ? `${recommended.fourcc ?? ""}|${recommended.width}|${recommended.height}|${recommended.fps ?? ""}`
          : "";
        // The device's own recommendation may sit at a different rate, in which
        // case fall back to the best option that is actually on offer here --
        // modeOptions already sorts target-meeting and largest first.
        const hasRecommended = options.some(option => option.key === recommendedKey);
        const fallbackKey = hasRecommended ? recommendedKey : (options[0]?.key || "");
        const selectedKey = match ? match.key : fallbackKey;

        modeSelect.innerHTML = options.length
          ? options.map(option => (
              `<option value="${escapeAttr(option.key)}" ${option.key === selectedKey ? "selected" : ""}>` +
              `${escapeAttr(option.label)}${option.key === recommendedKey ? " (recommended)" : ""}</option>`
            )).join("")
          : `<option value="">${escapeAttr(sharedFps ? `No mode at ${sharedFps}fps` : "No modes reported")}</option>`;

        // Rewrite the hidden fields when the exact key missed, which covers both
        // "snapped to a different mode" and "same mode, stale fourcc dropped".
        if (!exact && selectedKey) {
          applyMode(modeFromKey(selectedKey));
        }

        if (!device) {
          summary.textContent = "No device selected";
        } else if (!device.recordable) {
          summary.textContent = `${device.kind}: ${device.warning || "Choose a color camera stream."}`;
        } else {
          const note = hasCurrent ? "" : " - snapped to the best available";
          const at = sharedFps ? ` at ${sharedFps}fps` : "";
          const meeting = options.filter(option => option.meets).length;
          const reach = meeting
            ? `${meeting} of ${options.length} resolutions${at} reach ${limits().text}`
            : `no resolution${at} reaches ${limits().text}, recording anyway`;
          summary.textContent = `${device.kind || "Color camera"}: ${reach}${note}`;
        }
      }

      function applyMode({fourcc, width, height, fps}) {
        row.querySelector('[data-field="fourcc"]').value = fourcc || "";
        row.querySelector('[data-field="width"]').value = width || "";
        row.querySelector('[data-field="height"]').value = height || "";
        row.querySelector('[data-field="fps"]').value = fps || "";
      }

      sourceSelect.addEventListener("change", () => {
        row.querySelector('[data-field="width"]').value = "";
        row.querySelector('[data-field="height"]').value = "";
        row.querySelector('[data-field="fps"]').value = "";
        row.querySelector('[data-field="fourcc"]').value = "";
        // A different device changes what rates all three share, so re-derive
        // the shared rate and rebuild every row, not just this one.
        syncFrameRate();
      });

      modeSelect.addEventListener("change", () => {
        applyMode(modeFromKey(modeSelect.value));
      });

      cameraRows.push({row, rebuild: rebuildModes});
      rebuildModes();
    }

    function collectSettings() {
      const cameras = [...document.querySelectorAll(".camera-settings")].map(row => {
        const camera = {};
        row.querySelectorAll("[data-field]").forEach(input => camera[input.dataset.field] = input.value);
        const device = deviceByPath(camera.source);
        if (device && !device.recordable) {
          throw new Error(`${camera.display_name || camera.label} is set to ${device.kind}. ${device.warning || "Choose a color camera stream."}`);
        }
        const {min_width, min_height, min_fps, text, enforce} = limits();
        const name = camera.display_name || camera.label;
        const belowTarget = !(Number(camera.width) >= min_width && Number(camera.height) >= min_height)
          || (camera.fps && Number(camera.fps) < min_fps);
        // Only a hard block when the floor is being enforced. Otherwise the
        // server saves it and hands back a warning; refusing here would put the
        // machine back in the state where it cannot be configured at all.
        if (belowTarget && enforce) {
          throw new Error(`${name}: pick a mode of at least ${text}.`);
        }
        return camera;
      });
      return {
        backend: document.getElementById("backend").value,
        output_root: document.getElementById("outputRoot").value,
        video_extension: document.getElementById("videoExtension").value,
        video_codec: document.getElementById("videoCodec").value,
        preview_jpeg_width: document.getElementById("previewWidth").value,
        preview_fps: document.getElementById("previewFps").value,
        preview_jpeg_quality: document.getElementById("jpegQuality").value,
        take_digits: document.getElementById("takeDigits").value,
        cameras,
      };
    }

    document.getElementById("saveSettingsBtn").addEventListener("click", async () => {
      const label = document.getElementById("settingsStatus");
      const button = document.getElementById("saveSettingsBtn");
      try {
        button.disabled = true;
        label.textContent = "Saving settings...";
        const submitted = collectSettings();
        const payload = await postJson("/api/settings", submitted);
        clearActionError();
        showActionNotice("Saved, with warnings", payload.warnings);
        label.textContent = payload.reopening ? "Saved. Reopening cameras..." : "Saved.";
        // Update in place rather than re-fetching /api/settings: that endpoint
        // rescans camera devices, which would collide with the reopen that has
        // just started. renderCameras only needs the new sources to rebuild the
        // preview <img> tags.
        if (settings) settings.cameras = submitted.cameras;
        await refreshStatus();
      } catch (error) {
        label.textContent = "Not saved.";
        showActionError("Could not save settings", error.message);
      } finally {
        button.disabled = false;
      }
    });

    async function loadLibrary() {
      const payload = await getJson("/api/library");
      library = payload.vocabs;
      signers = payload.signers || [];
      renderSignerControls();
      if (!selectedWord || !library.some(item => item.slug === selectedWord)) {
        selectedWord = library.find(item => item.status !== "recorded")?.slug || library[0]?.slug || "";
      }
      renderRecordWordSelect();
      renderProgressSummary();
      renderWordSuggestions();
      renderWordList();
      updateTakeSelect();
      if (activePage === "review") {
        renderReview();
      } else {
        unloadReviewVideos(true);
      }
      updateRecordStatus();
    }

    // A word is recorded or it is not. There is no approval step, so nothing
    // here reports on how good the footage is -- only on whether it exists.
    function statusLabel(status) {
      if (status === "recorded") return "recorded";
      if (status === "not_recorded") return "not recorded";
      return status || "unknown";
    }

    function setStatusPill(element, status) {
      element.className = `status-pill ${status || ""}`;
      element.textContent = statusLabel(status);
    }

    function renderProgressSummary() {
      const listed = library.filter(item => item.sequence);
      const total = listed.length;
      const recorded = listed.filter(item => item.takes.length > 0).length;
      const mine = listed.filter(item => takesFor(item, selectedSigner).length > 0).length;
      const mandatoryTotal = listed.filter(item => item.mandatory === "yes").length;
      const mandatoryDone = listed.filter(item => item.mandatory === "yes" && item.takes.length > 0).length;
      const signerPart = selectedSigner ? ` | ${signerName(selectedSigner)}: ${mine}/${total}` : "";
      progressSummary.textContent =
        `${recorded}/${total} words recorded${signerPart} | mandatory ${mandatoryDone}/${mandatoryTotal}`;
    }

    function renderRecordWordSelect() {
      wordSelect.innerHTML = library.filter(item => item.sequence).map(item => {
        const mine = takesFor(item, selectedSigner).length;
        const counts = item.takes.length
          ? `${item.takes.length} take(s), ${mine} by this signer`
          : "not recorded";
        return `<option value="${escapeAttr(item.slug)}" ${item.slug === selectedWord ? "selected" : ""}>${escapeAttr(item.sequence)}. ${escapeAttr(item.word)} · ${escapeAttr(item.vocab_id)} · ${escapeAttr(counts)}</option>`;
      }).join("");
      const item = library.find(entry => entry.slug === wordSelect.value);
      if (item) setStatusPill(selectedWordStatus, item.status);
      updateRecordStatus();
    }

    wordSelect.addEventListener("change", () => {
      selectedWord = wordSelect.value;
      const item = library.find(entry => entry.slug === selectedWord);
      if (item) setStatusPill(selectedWordStatus, item.status);
      updateRecordStatus();
    });

    function renderWordSuggestions() {
      wordSuggestions.innerHTML = library.filter(item => item.sequence).map(item => (
        `<option value="${escapeAttr(item.word)}">${escapeAttr(item.sequence)} · ${escapeAttr(item.vocab_id)} · ${statusLabel(item.status)}</option>`
      )).join("") + library.filter(item => item.sequence).map(item => (
        `<option value="${escapeAttr(item.vocab_id)}">${escapeAttr(item.sequence)} · ${escapeAttr(item.word)} · ${statusLabel(item.status)}</option>`
      )).join("");
    }

    function matchesFilter(item) {
      const takes = takesFor(item, signerScope);
      if (activeFilter === "all") return true;
      if (activeFilter === "recorded") return takes.length > 0;
      if (activeFilter === "not_recorded") return takes.length === 0;
      if (activeFilter === "incomplete") return takes.some(take => take.complete === false);
      return true;
    }

    function matchesSearch(item) {
      const query = reviewSearch.value.trim().toLowerCase();
      if (!query) return true;
      return [item.word, item.vocab_id, item.sequence, item.slug, item.category].some(value => String(value || "").toLowerCase().includes(query));
    }

    function filteredLibrary() {
      return library.filter(item => matchesFilter(item) && matchesSearch(item));
    }

    function renderWordList() {
      wordList.innerHTML = "";
      const items = filteredLibrary();
      if (items.length === 0) {
        wordList.innerHTML = `<div class="hint">No words match this filter.</div>`;
        return;
      }
      for (const item of items) {
        const button = document.createElement("button");
        const takes = takesFor(item, signerScope);
        const who = item.signers?.length ? ` · signers ${item.signers.join(", ")}` : "";
        const scope = signerScope ? ` for ${signerName(signerScope)}` : who;
        button.innerHTML = `<span>${escapeAttr(item.sequence ? `${item.sequence}. ` : "")}${escapeAttr(item.word || item.name)}</span><br><span class="hint">${escapeAttr(item.vocab_id || item.slug)} · ${takes.length} take(s)${escapeAttr(scope)}</span>`;
        button.classList.toggle("active", item.slug === selectedWord);
        button.addEventListener("click", () => {
          selectedWord = item.slug;
          refreshSelection(true);
        });
        wordList.append(button);
      }
    }

    function refreshSelection(autoplay = false) {
      renderWordList();
      updateTakeSelect();
      renderReview(autoplay);
      renderRecordWordSelect();
      updateRecordStatus();
    }

    document.querySelectorAll("[data-filter]").forEach(button => {
      button.addEventListener("click", () => {
        activeFilter = button.dataset.filter;
        document.querySelectorAll("[data-filter]").forEach(item => item.classList.toggle("active", item === button));
        const first = filteredLibrary()[0];
        selectedWord = first ? first.slug : "";
        refreshSelection();
      });
    });

    signerFilter.addEventListener("change", () => {
      signerScope = signerFilter.value;
      if (!filteredLibrary().some(item => item.slug === selectedWord)) {
        selectedWord = filteredLibrary()[0]?.slug || "";
      }
      refreshSelection();
    });

    reviewSearch.addEventListener("input", () => {
      const exact = library.find(item => item.word === reviewSearch.value || item.vocab_id === reviewSearch.value);
      if (exact) selectedWord = exact.slug;
      else {
        const first = filteredLibrary()[0];
        selectedWord = first ? first.slug : "";
      }
      refreshSelection();
    });

    function visibleTakes() {
      const vocab = library.find(item => item.slug === selectedWord);
      return vocab ? takesFor(vocab, signerScope) : [];
    }

    // The word the take dropdown was last built for. A key like "1:1" exists
    // for almost every word, so the selection may only be carried over when the
    // word has not changed underneath it.
    let takeListSlug = "";

    function updateTakeSelect() {
      const previous = takeListSlug === selectedWord ? takeSelect.value : "";
      takeListSlug = selectedWord;
      const takes = visibleTakes();
      // Grouped by signer: take numbers restart per person, so a flat list
      // would show several "take 001" entries with nothing to tell them apart.
      const groups = new Map();
      for (const take of takes) {
        if (!groups.has(take.signer_label)) groups.set(take.signer_label, []);
        groups.get(take.signer_label).push(take);
      }
      takeSelect.innerHTML = [...groups].map(([label, group]) => (
        `<optgroup label="${escapeAttr(label)}">` + group.map(take => {
          const name = `take ${String(take.take).padStart(3, "0")}`;
          const note = take.complete === false ? ` - incomplete, ${take.angles}/${take.expected_angles} angles` : "";
          return `<option value="${escapeAttr(take.key)}">${escapeAttr(name + note)}</option>`;
        }).join("") + `</optgroup>`
      )).join("");
      if (previous && takes.some(take => take.key === previous)) takeSelect.value = previous;
    }

    function selectedTake() {
      return visibleTakes().find(take => take.key === takeSelect.value) || null;
    }

    function renderReview(autoplay = false) {
      // Must clear, not just unload: this function appends a fresh <section>
      // per angle, so leaving the old ones in place grows the page on every
      // word or take change.
      unloadReviewVideos(true);
      const vocab = library.find(item => item.slug === selectedWord);
      const take = selectedTake();
      reviewControls.classList.toggle("hidden", !take || take.files.length === 0);
      reviewWordStatus.classList.toggle("hidden", !vocab);
      if (vocab) setStatusPill(reviewWordStatus, vocab.status);
      reviewWordTitle.textContent = vocab?.word || "Choose a word";
      const rejected = Number(vocab?.rejected_takes || 0);
      reviewWordMeta.textContent = vocab
        ? `${vocab.sequence}. ${vocab.vocab_id} | ${takesFor(vocab, signerScope).length} take(s)`
          + (vocab.signers?.length ? ` | signers ${vocab.signers.join(", ")}` : "")
          + (rejected ? ` | ${rejected} in garbage` : "")
        : "";
      if (!take || take.files.length === 0) {
        const message = vocab ? `${vocab.word} has no take selected.` : "No recorded word selected.";
        reviewVideos.innerHTML = `<div class="review-empty">${escapeAttr(message)}</div>`;
        reviewStatus.textContent = vocab ? statusLabel(vocab.status) : "";
        return;
      }
      const incomplete = take.complete === false
        ? ` · INCOMPLETE: only ${take.angles} of ${take.expected_angles} angles were saved, re-record or reject this take`
        : "";
      reviewStatus.textContent = `${vocab?.word || selectedWord} · ${take.signer_label} · take ${String(take.take).padStart(3, "0")} · recorded ${take.modified_at.replace("T", " ")}${incomplete}`;
      for (const file of take.files) {
        const wrap = document.createElement("section");
        wrap.className = "camera";
        wrap.innerHTML = `<div class="video-title">${escapeAttr(file.label || file.name)}</div><video controls muted playsinline preload="metadata" src="${file.url}"></video>`;
        reviewVideos.append(wrap);
        // A failed transcode only shows up as a dead player, and the server
        // cannot log to the console from a request thread, so ask the endpoint
        // what went wrong and put the answer next to the video.
        wrap.querySelector("video").addEventListener("error", async () => {
          let message = "could not load this video";
          try {
            const response = await fetch(file.url);
            if (!response.ok) {
              const payload = await response.json().catch(() => null);
              if (payload && payload.error) message = payload.error;
            }
          } catch (_) {}
          const title = wrap.querySelector(".video-title");
          title.style.color = "var(--danger)";
          title.textContent = `${file.label || file.name} - ${message}`;
        });
      }
      if (autoplay) setTimeout(() => playAllVideos(), 300);
    }

    takeSelect.addEventListener("change", () => renderReview(true));
    document.getElementById("refreshLibraryBtn").addEventListener("click", () => loadLibrary().catch(reportFailure("Could not refresh the word list")));
    async function playAllVideos() {
      const videos = [...reviewVideos.querySelectorAll("video")];
      videos.forEach(video => video.currentTime = 0);
      for (const video of videos) {
        try { await video.play(); } catch (_) {}
      }
    }
    document.getElementById("playAllBtn").addEventListener("click", playAllVideos);
    document.getElementById("restartAllBtn").addEventListener("click", () => {
      reviewVideos.querySelectorAll("video").forEach(video => {
        video.pause();
        video.currentTime = 0;
      });
    });

    document.getElementById("rejectTakeBtn").addEventListener("click", async () => {
      const take = selectedTake();
      const vocab = library.find(item => item.slug === selectedWord);
      if (!selectedWord || !take || !vocab) return;
      const label = `${vocab.word} · ${take.signer_label} · take ${String(take.take).padStart(3, "0")}`;
      if (!confirm(`Reject ${label}?\n\nThe videos move to the garbage folder, so nothing is lost and they can be moved back by hand.`)) return;
      try {
        const payload = await postJson("/api/reject_take", {
          slug: selectedWord,
          signer: take.signer ?? "",
          take: take.take,
        });
        clearActionError();
        showActionNotice("Take rejected", [`${label} moved to ${payload.garbage_root}`]);
      } catch (error) {
        showActionError(`Could not reject ${label}`, error.message);
        return;
      }
      // loadLibrary() redraws everything and leaves selectedWord alone, so the
      // reviewer stays on this word and lands on its next remaining take --
      // which is what they want to look at after throwing one out.
      await loadLibrary().catch(reportFailure("Could not refresh the word list"));
    });

    async function boot() {
      // Each step reports and continues: a failure here used to abort boot
      // before the status poll was ever scheduled, leaving a dead page with
      // nothing on screen to say why.
      await loadSettings().catch(reportFailure("Could not load settings"));
      await refreshStatus();
      await loadLibrary().catch(reportFailure("Could not load the word list"));
      setInterval(refreshStatus, 500);
    }

    boot();
  </script>
</body>
</html>
"""


def json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=None).encode("utf-8")


def vocab_entry(row: dict[str, str], progress: dict[str, dict[str, str]]) -> dict[str, Any]:
    """A word with nothing recorded for it yet."""
    saved = progress.get(row["slug"], {})
    return {
        "slug": row["slug"],
        "name": row["word"],
        "word": row["word"],
        "vocab_id": row["vocab_id"],
        "sequence": row["sequence"],
        "set_no": row["set_no"],
        "mandatory": row["mandatory"],
        "status": saved.get("status", "not_recorded"),
        "rejected_takes": saved.get("rejected_takes", "0"),
        "signers": [],
        "takes": [],
    }


def scan_library(include_progress: bool = True) -> list[dict[str, Any]]:
    root = output_root()
    vocab_map = vocabulary_by_slug()
    progress = sync_progress_csv() if include_progress else read_progress_rows()
    if not root.exists():
        return [vocab_entry(row, progress) for row in load_vocabulary()]

    by_slug: dict[str, dict[str, Any]] = {}
    take_pattern = re.compile(r"_take_(\d+)\.")
    folder_to_label = {camera["folder"]: camera["display_name"] for camera in config.CAMERAS}
    folder_order = {camera["folder"]: index for index, camera in enumerate(config.CAMERAS)}
    for vocab_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        # Keyed by signer as well as take number: the same word signed by two
        # people is two separate sets of takes, both of which count.
        takes: dict[tuple[int | None, int], list[dict[str, Any]]] = {}
        for file_path in sorted(vocab_dir.rglob(f"*{config.VIDEO_EXTENSION}")):
            match = take_pattern.search(file_path.name)
            if not match:
                continue
            take = int(match.group(1))
            folder = file_path.parent.name
            rel = file_path.relative_to(root)
            # Takes recorded before signers existed sit one level higher, with
            # the word folder where the signer folder now goes.
            signer = signer_from_dir(file_path.parent.parent.name)
            takes.setdefault((signer, take), []).append(
                {
                    "name": file_path.name,
                    "label": folder_to_label.get(folder, folder),
                    "order": folder_order.get(folder, 99),
                    "path": str(file_path),
                    "url": f"/proxy/{quote(str(rel))}",
                    "modified_at": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )
        slug = vocab_dir.name
        vocab = vocab_map.get(slug)
        if takes:
            row = progress.get(slug, {})
            entries = [
                {
                    "signer": signer,
                    "signer_label": signer_label(signer),
                    # One value the take dropdown can round-trip, so the client
                    # never has to rebuild the (signer, take) pair by hand.
                    "key": f"{signer or ''}:{take}",
                    "take": take,
                    "files": sorted(files, key=lambda item: (item["order"], item["label"])),
                    # A take missing an angle cannot be reviewed or used.
                    "angles": len(files),
                    "expected_angles": len(config.CAMERAS),
                    "complete": len(files) >= len(config.CAMERAS),
                    "modified_at": max(item["modified_at"] for item in files),
                }
                # Unassigned takes sort first, then by signer, then by take.
                for (signer, take), files in sorted(takes.items(), key=lambda item: (item[0][0] or 0, item[0][1]))
            ]
            by_slug[slug] = {
                "slug": slug,
                "name": vocab["word"] if vocab else slug,
                "word": vocab["word"] if vocab else slug,
                "vocab_id": vocab["vocab_id"] if vocab else slug,
                "sequence": vocab["sequence"] if vocab else "",
                "set_no": vocab["set_no"] if vocab else "",
                "mandatory": vocab["mandatory"] if vocab else "",
                "status": row.get("status", "unlisted"),
                "rejected_takes": row.get("rejected_takes", "0"),
                "signers": sorted({entry["signer"] for entry in entries if entry["signer"]}),
                "takes": entries,
            }

    for vocab in load_vocabulary():
        by_slug.setdefault(vocab["slug"], vocab_entry(vocab, progress))

    return sorted(by_slug.values(), key=lambda item: int(float(item.get("sequence") or 999999)))


def safe_recording_path(raw_relative: str) -> Path | None:
    root = output_root()
    relative = Path(unquote(raw_relative))
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        return None
    return path


def ffmpeg_binary() -> str:
    """Locate ffmpeg for review transcodes.

    PATH is the usual answer, but a fresh `winget install` on Windows only
    updates PATH for newly opened shells, so an app started from the same
    terminal will not see it. Look in winget's install root before giving up.
    """
    configured = str(getattr(config, "FFMPEG_PATH", "") or "").strip()
    if configured:
        return configured

    found = shutil.which("ffmpeg")
    if found:
        return found

    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        if local:
            packages = Path(local) / "Microsoft" / "WinGet" / "Packages"
            for candidate in sorted(packages.glob("*FFmpeg*/**/bin/ffmpeg.exe")):
                return str(candidate)

    raise RuntimeError(
        "ffmpeg was not found. Install it (Windows: winget install Gyan.FFmpeg, "
        "Linux: apt install ffmpeg), then restart this app from a NEW terminal so "
        "it picks up the updated PATH. You can also set FFMPEG_PATH in "
        "camera_config_local.py to the full path of ffmpeg."
    )


def review_proxy_path(source: Path) -> Path:
    rel = source.relative_to(output_root())
    return review_cache_root() / rel.with_suffix(".h264.mp4")


def ensure_review_proxy(source: Path) -> Path:
    proxy = review_proxy_path(source)
    if proxy.exists() and proxy.stat().st_mtime >= source.stat().st_mtime:
        return proxy

    proxy.parent.mkdir(parents=True, exist_ok=True)
    temp = proxy.with_suffix(".tmp.mp4")
    command = [
        ffmpeg_binary(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    subprocess.run(command, check=True)
    temp.replace(proxy)
    return proxy


class RecorderHandler(BaseHTTPRequestHandler):
    server_version = "ThreeWebcamRecorder/2.0"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_bytes(APP_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/status":
            self.send_json({"ok": True, **STATE.status()})
            return
        if parsed.path == "/api/settings":
            self.send_json({"ok": True, **current_settings()})
            return
        if parsed.path == "/api/library":
            self.send_json({"ok": True, "vocabs": scan_library(), "signers": signer_options()})
            return
        if parsed.path == "/api/signers":
            self.send_json({"ok": True, "signers": signer_options()})
            return
        if parsed.path == "/api/vocabulary":
            self.send_json({"ok": True, "vocabulary": load_vocabulary(), "progress": list(sync_progress_csv().values())})
            return
        if parsed.path == "/stream":
            self.handle_stream(parsed.query)
            return
        if parsed.path.startswith("/media/"):
            self.handle_media(parsed.path.removeprefix("/media/"))
            return
        if parsed.path.startswith("/proxy/"):
            self.handle_proxy(parsed.path.removeprefix("/proxy/"))
            return
        self.send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        try:
            payload = self.read_json()
            if self.path == "/api/start":
                self.send_json({
                    "ok": True,
                    **STATE.start_recording(str(payload.get("vocab", "")), payload.get("signer")),
                })
                return
            if self.path == "/api/signers":
                signer = add_signer(payload.get("signer"))
                self.send_json({"ok": True, "signer": signer, "signers": signer_options()})
                return
            if self.path == "/api/stop":
                self.send_json({"ok": True, **STATE.stop_recording()})
                return
            if self.path == "/api/settings":
                with STATE.lock:
                    if STATE.recording:
                        raise RuntimeError("Stop recording before changing settings.")
                    if STATE.reopening:
                        raise RuntimeError("Camera settings are already being applied.")
                    old_cameras = [dict(camera) for camera in config.CAMERAS]
                    old_backend = str(config.CAMERA_BACKEND)
                warnings = apply_settings(payload)
                changed, refresh_devices = changed_camera_labels(
                    old_cameras,
                    config.CAMERAS,
                    old_backend,
                    str(config.CAMERA_BACKEND),
                )
                reopened = STATE.reopen_cameras_background(
                    changed_labels=changed,
                    refresh_devices=refresh_devices,
                )
                self.send_json({
                    "ok": True,
                    "reopening": reopened,
                    "warnings": warnings,
                    "changed_cameras": sorted(changed),
                })
                return
            if self.path == "/api/release_cameras":
                # Lets the operator hand the cameras to another program without
                # quitting, and take them back afterwards. Holding all three for
                # the life of the process is what makes them feel like hostages.
                with STATE.lock:
                    if STATE.recording:
                        raise RuntimeError("Stop recording before releasing the cameras.")
                    if STATE.reopening:
                        raise RuntimeError("The cameras are already being reopened.")
                STATE.close_cameras()
                self.send_json({"ok": True, "released": True})
                return
            if self.path == "/api/reopen_cameras":
                with STATE.lock:
                    if STATE.recording:
                        raise RuntimeError("Stop recording first.")
                    if STATE.reopening:
                        raise RuntimeError("The cameras are already being reopened.")
                STATE.reopen_cameras_background(refresh_devices=True)
                self.send_json({"ok": True, "reopening": True})
                return
            if self.path == "/api/reject_take":
                raw_signer = str(payload.get("signer", "")).strip()
                result = reject_take(
                    sanitize_vocab(str(payload.get("slug", ""))),
                    parse_signer(raw_signer) if raw_signer else None,
                    int(payload.get("take", 0)),
                )
                self.send_json({"ok": True, **result})
                return
            self.send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def handle_stream(self, query: str) -> None:
        params = parse_qs(query)
        label = params.get("label", [""])[0]

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        frame_interval = 1.0 / max(int(config.PREVIEW_FPS), 1)
        while True:
            # Look the worker up every frame. Saving settings replaces every
            # CameraWorker, so a stream that resolved one at connect time would
            # keep showing a dead camera for as long as the page stayed open.
            worker = STATE.worker_by_label(label)
            if worker is None:
                data = placeholder_jpeg("Reopening cameras..." if STATE.reopening else "Camera not open")
            else:
                frame = worker.latest_frame()
                if frame is not None:
                    data = self.encode_preview(frame)
                else:
                    stalled = worker.stalled_for()
                    data = placeholder_jpeg(
                        f"NO FRAMES FOR {stalled:.0f}s" if stalled else "Waiting for frame"
                    )
            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
            except ConnectionError:
                # Covers BrokenPipe/ConnectionReset plus ConnectionAborted,
                # which is what Windows raises when a preview tab closes.
                break
            time.sleep(frame_interval)

    def encode_preview(self, frame: np.ndarray) -> bytes:
        preview = fit_frame(frame, int(config.PREVIEW_JPEG_WIDTH or 0))
        ok, encoded = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), int(config.PREVIEW_JPEG_QUALITY)])
        return encoded.tobytes() if ok else placeholder_jpeg("JPEG error")

    def handle_media(self, raw_relative: str) -> None:
        path = safe_recording_path(raw_relative)
        if path is None:
            self.send_json({"ok": False, "error": "Media not found"}, HTTPStatus.NOT_FOUND)
            return
        self.send_video_file(path)

    def handle_proxy(self, raw_relative: str) -> None:
        source = safe_recording_path(raw_relative)
        if source is None:
            self.send_json({"ok": False, "error": "Media not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            proxy = ensure_review_proxy(source)
        except Exception as exc:
            # Print the traceback: the message alone ("cannot find the file
            # specified") does not say which file, and this runs in a handler
            # thread where the failure is otherwise invisible.
            traceback.print_exc()
            self.send_json(
                {"ok": False, "error": f"Could not prepare review video: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        try:
            self.send_video_file(proxy)
        except ConnectionError:
            pass

    def send_video_file(self, path: Path) -> None:
        file_size = path.stat().st_size
        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK
        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                if match.group(1):
                    start = int(match.group(1))
                if match.group(2):
                    end = int(match.group(2))
                status = HTTPStatus.PARTIAL_CONTENT

        start = max(0, min(start, file_size - 1))
        end = max(start, min(end, file_size - 1))
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        with path.open("rb") as file:
            file.seek(start)
            remaining = length
            while remaining > 0:
                chunk = file.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except ConnectionError:
                    # Windows raises ConnectionAborted when the player seeks
                    # away or the tab closes mid-download.
                    break
                remaining -= len(chunk)


def running_instance_url() -> str:
    """URL of a recorder already running here, or "" if there is none.

    Without this a second copy quietly takes the next free port and then fights
    the first one for the cameras, which surfaces as an unexplained failure to
    open them -- or, under Media Foundation, as a hang. The port doubles as the
    lock: only this app answers /api/status with a camera list.
    """
    url = f"http://{config.SERVER_HOST}:{int(config.SERVER_PORT)}"
    try:
        with urllib.request.urlopen(f"{url}/api/status", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return ""
    return url if isinstance(payload, dict) and "cameras" in payload else ""


def main() -> int:
    running = running_instance_url()
    if running:
        print(
            f"A recorder is already running at {running} and it is holding the cameras.\n"
            "Opening that one instead. Close it first if you meant to restart.",
            flush=True,
        )
        webbrowser.open(running)
        return 1

    server = make_server()
    STATE.reopen_cameras_background(refresh_devices=True)
    host, port = server.server_address
    url = f"http://{host}:{port}"
    print(f"Recorder running at {url}", flush=True)
    webbrowser.open(url)

    def stop_server(signum: int, frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop_server)
    signal.signal(signal.SIGTERM, stop_server)

    try:
        server.serve_forever()
    finally:
        STATE.close()
        server.server_close()
        print("Recorder stopped.", flush=True)
    return 0


def make_server() -> ThreadingHTTPServer:
    preferred_port = int(config.SERVER_PORT)
    for port in range(preferred_port, preferred_port + 20):
        try:
            return ThreadingHTTPServer((config.SERVER_HOST, port), RecorderHandler)
        except OSError as exc:
            # Hardcoding 98 only worked on Linux; Windows reports 10048 for a
            # busy port and 10013 for one the system has reserved. On Linux
            # EACCES means a privileged port, which retrying cannot fix, so
            # keep the original behaviour of raising there.
            retryable = {errno.EADDRINUSE}
            if os.name == "nt":
                retryable.add(errno.EACCES)
            if exc.errno not in retryable:
                raise
    raise RuntimeError(f"No free port found from {preferred_port} to {preferred_port + 19}.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe-msmf-index":
        try:
            probe_index = int(sys.argv[2])
        except ValueError:
            raise SystemExit("MSMF probe index must be an integer.")
        raise SystemExit(msmf_probe_process(probe_index))
    raise SystemExit(main())
