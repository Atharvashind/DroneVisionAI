# Night Surveillance Module — Phase 1

Real-time **Night Human Detection System** built on top of DroneVisionAI.

![Night Surveillance Phase 1 Demo](../assets/demo_phase1.png)

---

## Structure

```
surveillance/
├── __init__.py
├── night_enhance.py   # Low-light enhancement (gamma + CLAHE)
├── human_detect.py    # YOLOv8 human-only detection
├── alerts.py          # Bounding boxes, overlay text, console logging
└── main.py            # Full pipeline entry point

models/                # Place custom .pt weights here (optional)
test_videos/           # Drop test footage here
outputs/               # Recorded output videos saved here
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install ultralytics opencv-python numpy
```

### 2. Run with webcam
```bash
cd DroneVisionAI
python surveillance/main.py
```

### 3. Run with a video file
```bash
python surveillance/main.py --source test_videos/night_clip.mp4
```

### 4. Record output
```bash
python surveillance/main.py --source test_videos/night_clip.mp4 --record
```

### 5. Disable night enhancement (for already-bright footage)
```bash
python surveillance/main.py --no-enhance
```

### 6. Adjust gamma (higher = brighter)
```bash
python surveillance/main.py --gamma 2.5
```

---

## CLI Arguments

| Argument       | Default | Description                                      |
|----------------|---------|--------------------------------------------------|
| `--source`     | `0`     | Webcam index or path to video file               |
| `--record`     | off     | Save annotated video to `outputs/`               |
| `--no-enhance` | off     | Skip night enhancement                           |
| `--gamma`      | `2.0`   | Gamma correction strength (>1 = brighter)        |

---

## Pipeline

```
Frame → enhance_night_image() → detect_humans() → draw_alerts() → Display
                                                        ↓
                                               log_detection() (console)
```

---

## Notes

- YOLOv8n weights (`yolov8n.pt`) are downloaded automatically on first run.
- Only the **person** class is detected; all other objects are ignored.
- Confidence threshold is set to **0.5** (adjustable in `human_detect.py`).
- Press **Q** to quit the display window.
