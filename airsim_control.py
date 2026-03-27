import os
import time

import airsim
import requests


def main():
    # API endpoint for latest command; drone pushes to this API each frame
    api_url = os.getenv("DRONEVISION_API_URL", "http://127.0.0.1:8000/command")

    # Connect to AirSim
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)

    # Takeoff sequence
    client.takeoffAsync().join()
    print("🚁 Drone Ready")

    while True:
        try:
            res = requests.get(api_url, timeout=1.0).json()

            vx = float(res.get("vx", 0.0))
            vy = float(res.get("vy", 0.0))

            print(f"Command → vx: {vx}, vy: {vy}")

            # Move drone in velocity mode; keep z stable on ground level (Kinect-based tracking in image plane)
            client.moveByVelocityAsync(vx, vy, 0, 0.1)

        except Exception as e:
            print("Error while reading command or sending velocity:", e)

        time.sleep(0.1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAirSim control interrupted by user.")
    except Exception as exc:
        print("AirSim controller failed:", exc)
        raise