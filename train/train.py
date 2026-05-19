"""
train.py
--------
Fine-tune YOLOv8n on a night/dark human detection dataset.

Usage:
    python train/train.py

Requirements:
    pip install ultralytics

Steps for your teammate:
    1. Download a night dataset (LLVIP recommended)
    2. Organize it as:
         datasets/night_humans/
           images/train/   <- training images
           images/val/     <- validation images
           labels/train/   <- YOLO format .txt labels
           labels/val/     <- YOLO format .txt labels
    3. Update dataset.yaml path if needed
    4. Run this script
    5. Best weights saved to: runs/detect/night_human_finetune/weights/best.pt
    6. Copy best.pt to models/ and update MODEL_PATH in surveillance/human_detect.py
"""

from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL   = "yolov8n.pt"       # start from pretrained COCO weights
DATASET_YAML = "train/dataset.yaml"
PROJECT_NAME = "runs/detect"
RUN_NAME     = "night_human_finetune"

EPOCHS       = 50                 # increase to 100 for better accuracy
IMAGE_SIZE   = 640
BATCH_SIZE   = 16                 # reduce to 8 if GPU memory is limited
DEVICE       = 0                  # 0 = first GPU, 'cpu' for CPU-only
# ─────────────────────────────────────────────────────────────────────────────


def main():
    print("[INFO] Loading base model:", BASE_MODEL)
    model = YOLO(BASE_MODEL)

    print("[INFO] Starting fine-tuning...")
    results = model.train(
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=PROJECT_NAME,
        name=RUN_NAME,
        pretrained=True,          # fine-tune from COCO weights
        patience=10,              # early stopping if no improvement
        save=True,
        plots=True,               # saves training graphs
    )

    print("\n[INFO] Training complete.")
    print(f"[INFO] Best weights: {PROJECT_NAME}/{RUN_NAME}/weights/best.pt")
    print("[INFO] Copy best.pt to models/ and update MODEL_PATH in surveillance/human_detect.py")


if __name__ == "__main__":
    main()
