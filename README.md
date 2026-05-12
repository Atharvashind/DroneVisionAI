# DroneVisionAI

A portable Python drone vision project integrating YOLOv8 (ultralytics), PID control, FastAPI command sharing, AirSim simulation — and a real-time **Night Human Detection System**.

---

## 🚀 Project Overview

This repository connects four core modules:

| Module | Description |
|---|---|
| `api/server.py` | FastAPI endpoint for drone command sharing (`/update`, `/command`) |
| `detection/detect.py` | Camera capture + object detection + PID control loop |
| `detection/detector.py` | YOLOv8 + tracking model helper (auto-downloads if missing) |
| `airsim_control.py` | AirSim client reads API commands and moves the drone |
| `surveillance/` | **Night Human Detection System — Phase 1** (browser-based live stream) |

---

## 📁 Folder Structure

```
DroneVisionAI/
│
├── api/
│   └── server.py              # FastAPI drone command server
│
├── detection/
│   ├── detect.py              # Detection + PID controller runtime
│   └── detector.py            # YOLOv8 model loading, inference, tracking
│
├── surveillance/              # 🔍 Night Surveillance Module (Phase 1)
│   ├── night_enhance.py       # Low-light enhancement (gamma + CLAHE)
│   ├── human_detect.py        # YOLOv8n human-only detection
│   ├── alerts.py              # Bounding boxes, overlays, console logging
│   ├── main.py                # Full pipeline + browser MJPEG stream
│   └── README.md              # Surveillance module docs
│
├── models/                    # Place custom .pt weights here
├── test_videos/               # Drop test footage here (gitignored)
├── outputs/                   # Recorded outputs (gitignored)
│
├── airsim_control.py          # AirSim flight control loop
├── requirements.txt
└── .gitignore
```

---

## 🛠️ Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/Atharvashind/DroneVisionAI.git
   cd DroneVisionAI
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate   # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🔍 Night Surveillance System — Phase 1

Real-time human detection in dark/night footage, streamed live to a browser.

![Night Surveillance Phase 1 Demo](assets/demo_phase1.png)

### Pipeline
```
Webcam / Video → Night Enhancement → YOLOv8 Detection → Alert Overlay → Browser Stream
```

### Run

```bash
# Webcam (default)
python surveillance/main.py

# Video file
python surveillance/main.py --source test_videos/test_1.mp4

# Custom port
python surveillance/main.py --port 9090

# Adjust brightness
python surveillance/main.py --gamma 2.5

# Skip enhancement (for already-bright footage)
python surveillance/main.py --no-enhance
```

Then open your browser at **http://localhost:8080** (or your chosen port).

### What you see
- Green bounding boxes around every detected person
- `Person 87%` confidence label per detection
- Red **HUMAN DETECTED** banner when anyone is in frame
- FPS counter in the top-right corner
- Timestamped console alerts

### CLI Options

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or path to video file |
| `--no-enhance` | off | Skip night enhancement |
| `--gamma` | `2.0` | Brightness strength (higher = brighter) |
| `--port` | `8080` | Browser stream port |

> Press **Ctrl+C** in the terminal to stop.

---

## ▶️ Drone System — How to Run (3 terminals)

### Terminal 1 — FastAPI server
```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

### Terminal 2 — Detection + PID loop
```bash
python -m detection.detect
```

### Terminal 3 — AirSim controller
```bash
python airsim_control.py
```

> If the model is missing, `detection/detector.py` auto-downloads `yolov8s`.

---

## 🧩 AirSim Setup

1. Download AirSim from [github.com/microsoft/AirSim/releases](https://github.com/microsoft/AirSim/releases)
2. Open the `Blocks` environment and run it
3. Verify AirSim API is listening on `127.0.0.1:41451`
4. Optionally update `settings.json`:
   ```json
   {
     "SettingsVersion": 1.2,
     "SimMode": "Multirotor",
     "CameraDefaults": {
       "CaptureSettings": [{ "ImageType": 0, "Width": 640, "Height": 480 }]
     }
   }
   ```

---

## 📝 Low-end System Tips

- Use `yolov8n` instead of `yolov8s` for a lighter model:
  ```python
  MODEL_PATH = "yolov8n"
  ```
- Reduce frame size in `detection/detect.py`:
  ```python
  cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
  cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
  ```
- Add `time.sleep(0.2)` in `airsim_control.py` to reduce API polling rate

---

## 📌 Troubleshooting

| Issue | Fix |
|---|---|
| AirSim connection error | Ensure simulator is running and port 41451 is open |
| YOLO model not loading | Ensure `ultralytics` is installed and internet is available |
| FastAPI 500 error | Confirm `/command` endpoint is reachable at port 8000 |
| Wrong camera | Change `cv2.VideoCapture(0)` index to `1`, `2`, etc. |
| `cv2.imshow` error | Your OpenCV build has no GUI — use the browser stream instead |

---

## ⚙️ Portability Notes

- All code uses relative paths — run from the repository root
- `detection/detector.py` accepts both local path (`yolov8s.pt`) and model alias (`yolov8s`)
- Surveillance module is fully independent — does not touch drone control logic
