import airsim
import requests
import time

# Connect to AirSim
client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True)
client.armDisarm(True)

# Takeoff
client.takeoffAsync().join()

print("🚁 Drone Ready")

API_URL = "http://127.0.0.1:8000/command"

while True:
    try:
        res = requests.get(API_URL).json()

        vx = res["vx"]
        vy = res["vy"]

        print(f"Command → vx: {vx}, vy: {vy}")

        # Move drone
        client.moveByVelocityAsync(
            vx,   # forward/back
            vy,   # left/right
            0,    # z (keep stable for now)
            0.1
        )

    except Exception as e:
        print("Error:", e)

    time.sleep(0.1)