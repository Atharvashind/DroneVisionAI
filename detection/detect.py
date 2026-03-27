
import cv2
import requests
from detection.detector import DroneVisionDetector


# 🔥 PID CLASS
class PID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.prev_error = 0
        self.integral = 0

    def compute(self, error):
        self.integral += error

        # 🔥 prevent integral windup
        self.integral = max(-1000, min(1000, self.integral))
        derivative = error - self.prev_error

        output = (
            self.kp * error +
            self.ki * self.integral +
            self.kd * derivative
        )

        self.prev_error = error
        return output


API_URL = "http://127.0.0.1:8000/update"
MODEL_PATH = "yolov8s.pt"  # Local model path; falls back to ultralytics hub alias.


def send_command(vx, vy):
    try:
        requests.post(API_URL, json={"vx": vx, "vy": vy}, timeout=1.0)
    except Exception:
        # API may not be available yet; keep working in detection loop.
        pass


def main():
    detector = DroneVisionDetector(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Verify camera device is connected and available.")

    # 🔥 PID INIT
    pid_x = PID(0.02, 0.00005, 0.01)
    pid_y = PID(0.02, 0.00005, 0.01)
    prev_vx, prev_vy = 0, 0
    alpha = 0.7

    locked_id = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2

        detections = detector.detect(frame)

        # ✅ INIT VALUES (IMPORTANT)
        vx, vy = 0, 0
        direction = "STABLE"

        target = None

        # 🔒 LOCKED TARGET
        if locked_id is not None:
            for det in detections:
                if det["id"] == locked_id:
                    target = det
                    break

        # 🎯 AUTO SELECT
        if target is None and detections:
            target = detections[0]

        if target:
            x1, y1, x2, y2 = target["bbox"]

            tx = (x1 + x2) // 2
            ty = (y1 + y2) // 2

            dx = tx - cx
            dy = ty - cy

            # 🔥 DEAD ZONE
            if abs(dx) < 30:
                dx = 0
            if abs(dy) < 30:
                dy = 0

            # 🔥 PID raw output
            raw_vx = pid_x.compute(dx)
            raw_vy = pid_y.compute(dy)

            # 🔥 smoothing
            vx = int(alpha * prev_vx + (1 - alpha) * raw_vx)
            vy = int(alpha * prev_vy + (1 - alpha) * raw_vy)

            prev_vx, prev_vy = vx, vy

            # 🔥 adaptive scaling
            error_mag = (dx**2 + dy**2) ** 0.5
            scale = min(1.5, max(0.5, error_mag / 200))
            vx = int(vx * scale)
            vy = int(vy * scale)

            # 🔥 clamp
            vx = max(-5, min(5, vx))
            vy = max(-5, min(5, vy))

            # 🔥 DIRECTION (AFTER PID)
            if abs(vx) < 1 and abs(vy) < 1:
                direction = "STABLE"
            elif abs(dx) > abs(dy):
                direction = "RIGHT" if vx > 0 else "LEFT"
            else:
                direction = "DOWN" if vy > 0 else "UP"

            # 🔥 DRAW TARGET
            color = (0, 0, 255) if target["id"] == locked_id else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        # ✅ SEND TO API
        send_command(vx, vy)

        # 🔥 CROSSHAIR
        cv2.line(frame, (cx, 0), (cx, h), (255, 0, 0), 2)
        cv2.line(frame, (0, cy), (w, cy), (255, 0, 0), 2)

        # 🔥 UI TEXT
        cv2.putText(
            frame,
            f"DIR: {direction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2,
        )

        # DRAW ALL DETECTIONS
        frame = detector.draw(frame, detections)

        cv2.imshow("DroneVision Detection", frame)

        key = cv2.waitKey(1)

        # 🔒 LOCK
        if key == ord("l") and target:
            locked_id = target["id"]
            print(f"🔒 Locked ID: {locked_id}")

        # 🔓 UNLOCK
        if key == ord("u"):
            locked_id = None
            print("🔓 Unlocked")

        # ❌ EXIT
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDetected keyboard interrupt, exiting gracefully.")
    except Exception as e:
        print(f"Error in detection loop: {e}")
        raise