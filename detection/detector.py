import cv2
from ultralytics import YOLO
import supervision as sv


class DroneVisionDetector:
    def __init__(self, model_path, target_classes=None, confidence_threshold=0.5):
        self.model = YOLO(model_path)
        self.class_names = self.model.names
        self.target_classes = target_classes
        self.conf_threshold = confidence_threshold

        # 🔥 Initialize tracker
        self.tracker = sv.ByteTrack()

    def detect(self, frame):
        results = self.model(frame)[0]

        # Convert to supervision format
        detections = sv.Detections.from_ultralytics(results)

        # Apply tracking
        detections = self.tracker.update_with_detections(detections)

        annotated_frame = frame.copy()
        output = []

        for i in range(len(detections)):
            confidence = detections.confidence[i]
            class_id = detections.class_id[i]
            tracker_id = detections.tracker_id[i]

            if confidence < self.conf_threshold:
                continue

            class_name = self.class_names[class_id]

            # Target filter
            if self.target_classes is not None:
                if class_name not in self.target_classes:
                    continue

            x1, y1, x2, y2 = map(int, detections.xyxy[i])

            detection = {
                "id": int(tracker_id) if tracker_id is not None else -1,
                "class": class_name,
                "confidence": float(confidence),
                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }
            }

            output.append(detection)

            # Draw box + ID
            label = f"ID {tracker_id} {class_name} {confidence:.2f}"
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return output, annotated_frame