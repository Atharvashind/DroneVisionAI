"""
main.py
-------
Night Human Detection System — Phase 1 Pipeline
DroneVisionAI | Night Surveillance Module

Streams the annotated live feed two ways simultaneously:
  1. OpenCV window (local desktop)
  2. Browser via MJPEG stream at http://localhost:8080/video

Usage:
  python surveillance/main.py                        # webcam index 0
  python surveillance/main.py --source 1             # second webcam
  python surveillance/main.py --source test_videos/test_1.mp4
  python surveillance/main.py --no-enhance           # skip night enhancement
  python surveillance/main.py --gamma 2.5            # brighter enhancement
  python surveillance/main.py --port 8080            # change stream port
"""

from __future__ import annotations

import argparse
import sys
import time
import threading
from pathlib import Path

import cv2
import numpy as np

# ── FastAPI / streaming imports ───────────────────────────────────────────────
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn

# Add parent dir to path so imports work from any location
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surveillance.night_enhance import enhance_night_image
from surveillance.human_detect import detect_humans
from surveillance.alerts import draw_alerts, log_detection


# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_PATH     = "models/night_human.pt"   # fine-tuned night detection model
CONF_THRESHOLD = 0.5
# ─────────────────────────────────────────────────────────────────────────────


# ── Shared frame buffer (written by capture thread, read by web stream) ───────
_latest_frame: np.ndarray | None = None
_frame_lock = threading.Lock()


def _set_frame(frame: np.ndarray) -> None:
    global _latest_frame
    with _frame_lock:
        _latest_frame = frame.copy()


def _get_frame() -> np.ndarray | None:
    with _frame_lock:
        return _latest_frame.copy() if _latest_frame is not None else None


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def index():
    """Simple HTML page that embeds the MJPEG stream."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Night Surveillance — Phase 1</title>
        <style>
            body  { background:#111; color:#0f0; font-family:monospace;
                    display:flex; flex-direction:column;
                    align-items:center; justify-content:center;
                    min-height:100vh; margin:0; }
            h1    { font-size:1.2rem; margin-bottom:12px; letter-spacing:2px; }
            img   { border:2px solid #0f0; max-width:100%; }
            p     { font-size:0.8rem; color:#555; margin-top:8px; }
        </style>
    </head>
    <body>
        <h1>🔍 NIGHT SURVEILLANCE — PHASE 1</h1>
        <img src="/video" alt="Live Feed" />
        <p>DroneVisionAI | Real-Time Human Detection</p>
    </body>
    </html>
    """


def _mjpeg_generator():
    """Yield JPEG frames as a multipart MJPEG stream."""
    while True:
        frame = _get_frame()
        if frame is None:
            time.sleep(0.03)
            continue
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg.tobytes()
            + b"\r\n"
        )
        time.sleep(0.03)   # ~30 fps cap for the stream


@app.get("/video")
def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def _start_web_server(port: int) -> None:
    """Run uvicorn in a daemon thread so it doesn't block the main loop."""
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Night Human Detection System (Phase 1)"
    )
    parser.add_argument(
        "--source", default="0",
        help="Webcam index (e.g. 0) or path to video file",
    )
    parser.add_argument(
        "--no-enhance", action="store_true",
        help="Disable night enhancement",
    )
    parser.add_argument(
        "--gamma", type=float, default=2.0,
        help="Gamma value for night enhancement (default: 2.0)",
    )
    parser.add_argument(
        "--port", type=int, default=8080,
        help="Port for the browser MJPEG stream (default: 8080)",
    )
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────
def open_source(source: str) -> cv2.VideoCapture:
    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")
    return cap


def draw_fps(frame: np.ndarray, fps: float) -> None:
    text = f"FPS: {fps:.1f}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    x = frame.shape[1] - tw - 10
    cv2.putText(frame, text, (x, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)


# ── Main pipeline ─────────────────────────────────────────────────────────────
def run(args: argparse.Namespace) -> None:
    print("=" * 55)
    print("  DroneVisionAI — Night Human Detection System")
    print("  Phase 1 | Real-Time Surveillance Pipeline")
    print("=" * 55)
    print(f"[INFO] Video source  : {args.source}")
    print(f"[INFO] Enhancement   : {'OFF' if args.no_enhance else 'ON'} (gamma={args.gamma})")
    print(f"[INFO] Model         : {MODEL_PATH}  (Kaggle fine-tuned)  |  Conf: {CONF_THRESHOLD}")
    print(f"[INFO] Browser stream: http://localhost:{args.port}")
    print("[INFO] Open the URL above in your browser to watch the live feed.")
    print("[INFO] Press Ctrl+C in this terminal to stop.\n")

    # Start web server in background thread
    web_thread = threading.Thread(
        target=_start_web_server, args=(args.port,), daemon=True
    )
    web_thread.start()

    # Open video source
    try:
        cap = open_source(args.source)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    fps        = 0.0
    frame_count = 0
    fps_timer  = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream. Exiting.")
            break

        frame_count += 1

        # 1. Night enhancement
        if not args.no_enhance:
            frame = enhance_night_image(frame, gamma=args.gamma)

        # 2. Human detection
        detections = detect_humans(
            frame, model_path=MODEL_PATH,
            confidence_threshold=CONF_THRESHOLD
        )

        # 3. Draw boxes + alert overlay
        if detections:
            draw_alerts(frame, detections)
            log_detection(len(detections), frame_index=frame_count)

        # 4. FPS overlay
        elapsed = time.time() - fps_timer
        if elapsed >= 0.5:
            fps = frame_count / elapsed
            frame_count = 0
            fps_timer = time.time()
        draw_fps(frame, fps)

        # 5. Push to browser stream buffer
        _set_frame(frame)

    cap.release()
    print("[INFO] Pipeline stopped cleanly.")


if __name__ == "__main__":
    run(parse_args())
