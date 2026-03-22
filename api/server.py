from fastapi import FastAPI

app = FastAPI()

latest_command = {"vx": 0, "vy": 0}

@app.get("/")
def home():
    return {"message": "Drone Vision API running"}

@app.get("/command")
def get_command():
    return latest_command

@app.post("/update")
def update_command(cmd: dict):
    global latest_command
    latest_command["vx"] = cmd.get("vx", 0)
    latest_command["vy"] = cmd.get("vy", 0)
    return {"status": "updated"}