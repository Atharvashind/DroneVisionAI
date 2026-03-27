# DroneVisionAI

A portable Python drone vision project integrating YOLOv8 (ultralytics), PID control, FastAPI command sharing, and AirSim simulation.

## 🚀 Project Overview

This repository is designed to connect 3 modules:
- `api/server.py`: FastAPI endpoint for command sharing (`/update`, `/command`).
- `detection/detect.py`: camera capture + object detection + PID control loop sending `vx`, `vy`.
- `detection/detector.py`: YOLOv8 + tracking model helper (auto-download model if missing).
- `airsim_control.py`: AirSim client reads the API command and moves the drone.

## 📁 Folder Structure

- `api/`
  - `server.py` : FastAPI command server.
- `detection/`
  - `detect.py` : detection + PID controller runtime.
  - `detector.py` : YOLOv8 model loading, inference, tracking, draw helpers.
- `airsim_control.py`: AirSim flight control loop.
- `requirements.txt`: dependency list.
- `.gitignore` : ignore venv, caches, checkpoints.

## 🛠️ Setup Instructions

1. Clone repository:
   ```bash
   git clone https://your-git-host.com/DroneVisionAI.git
   cd DroneVisionAI
   ```

2. Create and activate a virtual environment (Windows example):
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Start AirSim:
   - Follow [AirSim Blocks Setup](#airsim-blocks-setup) below.

5. Start API and processes in separate consoles (see below).

## ▶️ How to Run (3 terminals)

### 1) Start FastAPI server

```bash
cd DroneVisionAI/api
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

### 2) Start Detection + PID loop

```bash
cd DroneVisionAI
python -m detection.detect
```

### 3) Start AirSim controller

```bash
cd DroneVisionAI
python airsim_control.py
```

> If `detection.detect` fails due to a missing model, `detection/detector.py` will auto-download `yolov8s`.

## 🧩 AirSim Blocks Setup

1. Download AirSim from https://github.com/microsoft/AirSim/releases or build from source.
2. Open `Blocks` environment:
   - `AirSimuildlocks











































- Consider adding command-line args with `argparse` for camera indices, queues, and PID gains.- Use `pip install -e .` style or add a small setup script if needed.## 🎯 Development- `airsim` connection errors: ensure AirSim simulator is running and port is open.- YOLO model not loaded: ensure `ultralytics` is installed and internet access is available for first download.- 500 errors from FastAPI: confirm `/command` endpoint is reachable.## 📌 Troubleshooting- Close other CPU/GPU-intensive apps.  ```  MODEL_PATH = "yolov8n"  ```python- Use `yolov8n` in `MODEL_PATH` for lighter model:- Decrease subscription rate to API updates, e.g. `time.sleep(0.2)` in `airsim_control.py`.  ```  cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  ```python- Set reduced frame size in `detection/detect.py`:## 📝 Low-end System Tips- For unsupported camera devices, change `cv2.VideoCapture(0)` index.- Run from repository root to make imports stable.- All code uses relative paths and no hardcoded absolute paths.- `detection/detector.py` accepts both local model path (`yolov8s.pt`) and model alias (`yolov8s`).## ⚙️ Portability / Cross-platform Notes   ```   }     "CameraDefaults": { "CaptureSettings": [{ "ImageType": 0, "Width": 640, "Height": 480 }] }     "SimMode": "Multirotor",     "SettingsVersion": 1.2,   {   ```json4. If required, update `settings.json` to adjust environment and camera settings:3. Verify that Unreal engine is running and AirSim API is listening (default 127.0.0.1:41451).un.bat` (Windows) or `./run.sh` (Linux)