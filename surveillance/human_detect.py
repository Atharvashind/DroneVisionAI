"""
human_detect.py
---------------
Human detection using YOLOv8 (Ultralytics).

Only the 'person' class (COCO class index 0) is returned.
All other detected objects are silently ignored.
"""

from __future__ import annotations

import numpy as np
from ultralytics import YOLO

# COCO class index for 'person'
_PERSON_CLASS_ID = 0

# Module-level model instance (loaded once, reused every frame)
_model: YOLO | None = None


def _get_model(model_path: str = "yolov8n.pt") -> YOLO:
    """
    Lazy-load the YOLO model.
    Downloads yolov8n.pt automatically on first run if not present locally.
    """
    global _model
    if _model is None:
        print(f"[INFO] Loading YOLO model: {model_path}")
        _model = YOLO(model_path)
        print("[INFO] Model loaded successfully.")
    return _model


def detect_humans(
    frame: np.ndarray,
    model_path: str = "yolov8n.pt",
    confidence_threshold: float = 0.5,
) -> list[dict]:
    """
    Detect humans in a single BGR frame.

    Parameters
    ----------
    frame                : BGR image (numpy array) from OpenCV
    model_path           : path to YOLOv8 weights file (default: yolov8n.pt)
    confidence_threshold : minimum confidence to accept a detection (default 0.5)

    Returns
    -------
    List of dicts, each with:
        {
            "bbox":       (x1, y1, x2, y2),   # int pixel coordinates
            "confidence": float                # 0.0 – 1.0
        }
    Returns an empty list if no humans are detected.
    """
    if frame is None or frame.size == 0:
        return []

    model = _get_model(model_path)

    # Run inference; verbose=False suppresses per-frame console spam
    results = model(frame, verbose=False)

    detections: list[dict] = []

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # Filter: only persons above confidence threshold
            if cls_id != _PERSON_CLASS_ID or conf < confidence_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": round(conf, 3),
                }
            )

    return detections
