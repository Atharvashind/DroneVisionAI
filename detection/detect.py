import cv2
from detection.detector import DroneVisionDetector

locked_id = None


def main():
    global locked_id

    detector = DroneVisionDetector(
        "D:/PROJECTS/DroneVisionAI/yolov8s.pt",
        target_classes=["person"],
        confidence_threshold=0.5
    )

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        frame_center_x = w // 2
        frame_center_y = h // 2

        detections, annotated_frame = detector.detect(frame)

        # 🔵 Draw center point
        cv2.circle(annotated_frame, (frame_center_x, frame_center_y), 5, (255, 0, 0), -1)

        # 🎯 LOCK + FOLLOW
        if locked_id is not None:
            for det in detections:
                if det["id"] == locked_id:

                    x1 = det["bbox"]["x1"]
                    y1 = det["bbox"]["y1"]
                    x2 = det["bbox"]["x2"]
                    y2 = det["bbox"]["y2"]

                    # 🎯 Target center
                    target_center_x = (x1 + x2) // 2
                    target_center_y = (y1 + y2) // 2

                    # 🔴 Draw target center
                    cv2.circle(annotated_frame, (target_center_x, target_center_y), 5, (0, 0, 255), -1)

                    # 🔥 FIXED MOVEMENT LOGIC (NO OVERWRITE)
                    dx = target_center_x - frame_center_x
                    dy = target_center_y - frame_center_y

                    command = "STABLE"

                    # Priority: Horizontal first
                    if abs(dx) > 50:
                        if dx > 0:
                            command = "RIGHT"
                        else:
                            command = "LEFT"

                    # Only if horizontal is stable
                    elif abs(dy) > 50:
                        if dy > 0:
                            command = "DOWN"
                        else:
                            command = "UP"

                    print(f"COMMAND: {command}")

                    # 🔴 Draw locked box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

                    # 🔴 Show command
                    cv2.putText(
                        annotated_frame,
                        f"CMD: {command}",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

        cv2.imshow("DroneVision AI", annotated_frame)

        key = cv2.waitKey(1) & 0xFF

        # 🔒 Lock first detected person
        if key == ord('l'):
            if len(detections) > 0:
                locked_id = detections[0]["id"]
                print(f"🔒 Locked ID: {locked_id}")

        # 🔓 Unlock
        if key == ord('u'):
            locked_id = None
            print("🔓 Unlocked")

        # ❌ Quit
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()