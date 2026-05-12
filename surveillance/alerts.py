"""
alerts.py
---------
Visual and console alert helpers for the Night Surveillance System.

Responsibilities:
  - Draw green bounding boxes around detected humans
  - Overlay "HUMAN DETECTED" alert text on the frame
  - Log detections to the console with timestamps
"""

from __future__ import annotations

import datetime
import cv2
import numpy as np


# ── Visual style constants ────────────────────────────────────────────────────
BOX_COLOR       = (0, 255, 0)       # Green (BGR)
BOX_THICKNESS   = 2

ALERT_TEXT      = "HUMAN DETECTED"
ALERT_COLOR     = (0, 0, 255)       # Red (BGR) – high visibility on dark frames
ALERT_FONT      = cv2.FONT_HERSHEY_SIMPLEX
ALERT_SCALE     = 0.9
ALERT_THICKNESS = 2

CONF_COLOR      = (0, 255, 0)       # Green for confidence label
CONF_FONT       = cv2.FONT_HERSHEY_SIMPLEX
CONF_SCALE      = 0.55
CONF_THICKNESS  = 1
# ─────────────────────────────────────────────────────────────────────────────


def draw_alerts(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """
    Draw bounding boxes and alert overlay on the frame.

    Parameters
    ----------
    frame      : BGR image (numpy array) – will be modified in-place
    detections : list returned by detect_humans()
                 Each item: {"bbox": (x1,y1,x2,y2), "confidence": float}

    Returns
    -------
    The annotated frame (same object, modified in-place for speed).
    """
    if not detections:
        return frame

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = det["confidence"]

        # --- Bounding box ---
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)

        # --- Confidence label above the box ---
        label = f"Person {conf:.0%}"
        label_y = max(y1 - 8, 15)          # keep label inside frame top
        cv2.putText(
            frame, label,
            (x1, label_y),
            CONF_FONT, CONF_SCALE, CONF_COLOR, CONF_THICKNESS,
            cv2.LINE_AA,
        )

    # --- Global "HUMAN DETECTED" banner (top-left corner) ---
    cv2.putText(
        frame, ALERT_TEXT,
        (10, 35),
        ALERT_FONT, ALERT_SCALE, ALERT_COLOR, ALERT_THICKNESS,
        cv2.LINE_AA,
    )

    return frame


def log_detection(num_humans: int, frame_index: int | None = None) -> None:
    """
    Print a timestamped detection event to the console.

    Parameters
    ----------
    num_humans  : number of humans detected in this frame
    frame_index : optional frame counter for reference
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    frame_info = f" | Frame #{frame_index}" if frame_index is not None else ""
    print(
        f"[ALERT] {timestamp}{frame_info} — "
        f"{num_humans} human(s) detected"
    )
