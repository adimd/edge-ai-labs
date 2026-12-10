"""The "cloud": a FastAPI server that runs the gesture model on raw IMU data.

Run it on its own with:
    uvicorn server:app --port 8000          (from this folder)
NETWORK_DELAY_MS adds a fixed delay to every request, to act like a far-away server.
"""
import os
import pathlib
import sys
import time

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from edgelab.features import imu_features  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DELAY_S = float(os.environ.get("NETWORK_DELAY_MS", "0")) / 1000

app = FastAPI(title="Gesture model in the cloud")
_model = None


def model():
    global _model
    if _model is None:
        _model = dict(np.load(HERE / "results" / "gesture_model.npz"))
    return _model


class Window(BaseModel):
    samples: list[list[float]]      # 100 rows of 6 axes


@app.post("/predict")
def predict(w: Window):
    if DELAY_S:
        time.sleep(DELAY_S)
    m = model()
    x = (imu_features(np.array(w.samples)) - m["mu"]) / m["sd"]
    a = x
    n_layers = int(m["n_layers"])
    for i in range(n_layers):
        a = a @ m[f"W{i}"] + m[f"b{i}"]
        if i < n_layers - 1:
            a = np.maximum(a, 0)
    return {"gesture": int(a.argmax())}
