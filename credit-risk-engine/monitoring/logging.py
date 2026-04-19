import json
from datetime import datetime

def log_prediction(data, filename="logs.json"):
    data["timestamp"] = str(datetime.now())

    try:
        with open(filename, "r") as f:
            logs = json.load(f)
    except:
        logs = []

    logs.append(data)

    with open(filename, "w") as f:
        json.dump(logs, f, indent=4)
