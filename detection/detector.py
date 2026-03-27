import cv2
from pathlib import Path
from ultralytics import YOLO


class DroneVisionDetector:
    def __init__(self, model_path):
        # model_path can be a local checkpoint (yolov8s.pt) or ultralytics alias (yolov8s)
        self.model_path = Path(model_path)

        if self.model_path.exists():
            model_source = str(self.model_path)
        else:
            # Auto-download from ultralytics hub using model alias if local file is missing
            model_alias = self.model_path.stem
            model_source = model_alias if model_alias else "yolov8s"

        self.model = YOLO(model_source)
        self.class_names = self.model.names

    def detect(self, frame):
        # 🔥 ENABLE TRACKING
        results = self.model.track(frame, persist=True)[0]

        detections = []

        if results.boxes is None:
            return detections

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # ✅ ONLY PERSON
            if cls_id != 0:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ✅ TRACK ID
            track_id = int(box.id[0]) if box.id is not None else -1

            detections.append({
                "id": track_id,
                "class": self.class_names.get(cls_id, "unknown"),
                "confidence": conf,
                "bbox": (x1, y1, x2, y2),
            })

        return detections

    def draw(self, frame, detections):
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]

            label = f'ID {det["id"]} person {det["confidence"]:.2f}'

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        return frame