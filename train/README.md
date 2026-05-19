# Fine-Tuning Guide — Night Human Detection

This folder contains everything your teammate needs to fine-tune YOLOv8n on a night dataset and integrate it back into the surveillance system.

---

## Recommended Datasets

| Dataset | Description | Link |
|---|---|---|
| **LLVIP** | Infrared + visible night pedestrian pairs — best for this use case | [github.com/bupt-ai-cz/LLVIP](https://github.com/bupt-ai-cz/LLVIP) |
| **NightOwls** | Large-scale pedestrian detection at night | [nightowls-dataset.org](https://www.nightowls-dataset.org/) |
| **ExDark** | Low-light images across 12 classes including person | [github.com/cs-chan/Exclusively-Dark-Image-Dataset](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) |

---

## Step-by-Step for Your Teammate

### 1. Clone the repo and switch to the right branch
```bash
git clone https://github.com/Atharvashind/DroneVisionAI.git
cd DroneVisionAI
git checkout feature/night-surveillance-phase1
pip install -r requirements.txt
```

### 2. Download a dataset (LLVIP recommended)
```bash
# Example structure after download:
datasets/night_humans/
  images/
    train/   ← training images (.jpg/.png)
    val/     ← validation images
  labels/
    train/   ← YOLO format .txt files
    val/
```

> LLVIP already provides YOLO-format labels. For other datasets use [Roboflow](https://roboflow.com) to convert.

### 3. Update dataset path if needed
Edit `train/dataset.yaml`:
```yaml
path: ../datasets/night_humans
```

### 4. Run training
```bash
python train/train.py
```

Training output and graphs saved to `runs/detect/night_human_finetune/`

### 5. Integrate the trained model
```bash
# Copy best weights to models/
cp runs/detect/night_human_finetune/weights/best.pt models/night_human.pt
```

Then update `surveillance/human_detect.py`:
```python
# Change this line
_model = YOLO("yolov8n.pt")

# To this
_model = YOLO("models/night_human.pt")
```

Or pass it via CLI:
```bash
python surveillance/main.py   # MODEL_PATH is set in main.py
```

Just update `MODEL_PATH` in `surveillance/main.py`:
```python
MODEL_PATH = "models/night_human.pt"
```

### 6. Run the updated surveillance system
```bash
python surveillance/main.py --source test_videos/test_1.mp4
```

---

## Tips

- Use `epochs=100` and `batch=8` on a low-end GPU
- `patience=10` means training stops early if no improvement for 10 epochs
- LLVIP has ~15,000 image pairs — enough for solid fine-tuning
- After training, check `runs/detect/night_human_finetune/` for precision/recall graphs
