"""Shared helpers for the RK3576 fish-tracking simulation.

No board, no camera, no ROS.  Pure Python/OpenCV/NumPy so the same
geometry and event code can later be ported to C++ on the target.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_tracker_cfg(path: str | Path) -> SimpleNamespace:
    """Load the existing ultralytics bytetrack.yaml as a plain namespace."""
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    defaults = {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.4,
        "track_buffer": 60,
        "match_thresh": 0.7,
        "fuse_score": True,
    }
    defaults.update(cfg or {})
    return SimpleNamespace(**defaults)


@dataclass
class Geometry:
    center_left: float = 0.28
    center_right: float = 0.28
    center_top: float = 0.24
    center_bottom: float = 0.24
    warning_left: float = 0.10
    warning_right: float = 0.10
    warning_top: float = 0.08
    warning_bottom: float = 0.08
    approach_left: float = 0.15
    approach_right: float = 0.15
    approach_top: float = 0.12
    approach_bottom: float = 0.12

    def margins(self, cx: float, cy: float, w: int, h: int) -> dict[str, float]:
        return {
            "L": cx / max(w - 1, 1),
            "R": (w - 1 - cx) / max(w - 1, 1),
            "T": cy / max(h - 1, 1),
            "B": (h - 1 - cy) / max(h - 1, 1),
        }

    def violations(self, m: dict[str, float]) -> dict[str, float]:
        return {
            "L": self.warning_left - m["L"],
            "R": self.warning_right - m["R"],
            "T": self.warning_top - m["T"],
            "B": self.warning_bottom - m["B"],
        }

    def inside_center(self, m: dict[str, float]) -> bool:
        return (
            m["L"] >= self.center_left
            and m["R"] >= self.center_right
            and m["T"] >= self.center_top
            and m["B"] >= self.center_bottom
        )

    def approach_violations(self, m: dict[str, float]) -> dict[str, float]:
        return {
            "L": self.approach_left - m["L"],
            "R": self.approach_right - m["R"],
            "T": self.approach_top - m["T"],
            "B": self.approach_bottom - m["B"],
        }

    def inside_approach(self, m: dict[str, float]) -> bool:
        return (
            m["L"] >= self.approach_left
            and m["R"] >= self.approach_right
            and m["T"] >= self.approach_top
            and m["B"] >= self.approach_bottom
        )

    def approach_line_point(self, line: str, cx: float, cy: float, w: int, h: int) -> tuple[float, float]:
        if line == "L":
            return self.approach_left * (w - 1), cy
        if line == "R":
            return (1.0 - self.approach_right) * (w - 1), cy
        if line == "T":
            return cx, self.approach_top * (h - 1)
        return cx, (1.0 - self.approach_bottom) * (h - 1)

    def line_point(self, line: str, cx: float, cy: float, w: int, h: int) -> tuple[float, float]:
        if line == "L":
            return self.warning_left * (w - 1), cy
        if line == "R":
            return (1.0 - self.warning_right) * (w - 1), cy
        if line == "T":
            return cx, self.warning_top * (h - 1)
        return cx, (1.0 - self.warning_bottom) * (h - 1)


def bearing_deg(cx: float, cy: float, w: int, h: int, hfov_deg: float, vfov_deg: float) -> tuple[float, float]:
    nx = (cx - (w - 1) / 2.0) / max(w - 1, 1)
    ny = (cy - (h - 1) / 2.0) / max(h - 1, 1)
    az = math.degrees(math.atan(nx * 2.0 * math.tan(math.radians(hfov_deg) / 2.0)))
    el = math.degrees(math.atan(ny * 2.0 * math.tan(math.radians(vfov_deg) / 2.0)))
    return az, el


def draw_geometry(frame: np.ndarray, g: Geometry) -> None:
    h, w = frame.shape[:2]
    c1 = (int(g.center_left * (w - 1)), int(g.center_top * (h - 1)))
    c2 = (int((1 - g.center_right) * (w - 1)), int((1 - g.center_bottom) * (h - 1)))
    cv2.rectangle(frame, c1, c2, (0, 220, 0), 2)
    w1 = (int(g.warning_left * (w - 1)), int(g.warning_top * (h - 1)))
    w2 = (int((1 - g.warning_right) * (w - 1)), int((1 - g.warning_bottom) * (h - 1)))
    cv2.rectangle(frame, w1, w2, (0, 215, 255), 1)
    a1 = (int(g.approach_left * (w - 1)), int(g.approach_top * (h - 1)))
    a2 = (int((1 - g.approach_right) * (w - 1)), int((1 - g.approach_bottom) * (h - 1)))
    cv2.rectangle(frame, a1, a2, (255, 255, 0), 1)
    cv2.putText(frame, "CENTER", (c1[0] + 4, c1[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, "APPROACH", (a1[0] + 4, a1[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, "WARNING", (w1[0] + 4, w1[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1, cv2.LINE_AA)


def draw_tracks(
    frame: np.ndarray,
    tracks: np.ndarray,
    names: dict[int, str] | list[str],
    locked_id: int | None,
    geometry: Geometry,
) -> None:
    h, w = frame.shape[:2]
    for row in tracks:
        if len(row) < 7:
            continue
        x1, y1, x2, y2 = [float(v) for v in row[:4]]
        tid = int(row[4])
        score = float(row[5])
        cls = int(row[6])
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        m = geometry.margins(cx, cy, w, h)
        v = geometry.violations(m)
        maxv = max(v.values())
        is_locked = locked_id is not None and tid == locked_id
        color = (0, 0, 255) if maxv > 0 else ((0, 255, 0) if is_locked else (255, 160, 0))
        thickness = 3 if is_locked else 2
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        label = f"ID {tid}"
        if isinstance(names, dict):
            name = str(names.get(cls, cls))
        else:
            name = str(names[cls]) if 0 <= cls < len(names) else str(cls)
        if name and name not in {"Fish", "item", "fish"}:
            label += f" {name}"
        label += f" {score:.2f}"
        cv2.putText(frame, label, (int(x1), max(12, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        if is_locked:
            cv2.putText(frame, "LOCK", (int(x1), min(h - 6, int(y2) + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)


def fmt_ts_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass
class EventState:
    last_frame: int = -10**9
    consecutive: int = 0
    last_line: str | None = None
    event_id: int = 0
    last_event_mono: float = -1e9
    recent_text: str = ""
    recent_until: float = -1e9


def check_event(
    state: EventState,
    tid: int,
    line: str,
    bbox: tuple[float, float, float, float],
    frame_idx: int,
    now_mono: float,
    cooldown_ms: int,
    confirm_frames: int,
) -> dict[str, Any] | None:
    """Very small event gate: same track, same boundary, N analysis frames."""
    if frame_idx - state.last_frame > 3 or state.last_line != line:
        state.consecutive = 1
    else:
        state.consecutive += 1
    state.last_frame = frame_idx
    state.last_line = line
    if state.consecutive < confirm_frames:
        return None
    if (now_mono - state.last_event_mono) * 1000.0 < cooldown_ms:
        return None
    state.consecutive = 0
    state.last_event_mono = now_mono
    state.event_id += 1
    x1, y1, x2, y2 = bbox
    return {
        "event_id": state.event_id,
        "frame": frame_idx,
        "track_id": tid,
        "line": line,
        "bbox": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
    }
