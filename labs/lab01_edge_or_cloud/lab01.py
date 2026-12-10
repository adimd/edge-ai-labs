# %% [markdown]
# # Lab 1: Edge or cloud?
# Run the same gesture model on the "device" (this process) and in the "cloud"
# (a FastAPI server), then compare time per decision and bytes sent.
# Run the whole file, or cell by cell in VS Code ("Run Cell" above each # %%).

# %% Setup
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import requests

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, features as F, nn, utils  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = utils.results_dir(__file__)
PORT = 8765
DELAY_MS = int(os.environ.get("NETWORK_DELAY_MS", "40"))   # pretend round trip to a far server
N_CALLS = 20 if utils.FAST else 100

# %% 1. Train a small gesture model and save it for the server
utils.header("1. Train the gesture model")
G, y = data.make_gesture_dataset(40 if utils.FAST else 80)
feats = F.imu_feature_batch(G)
Xtr, ytr, Xte, yte = data.split(feats, y)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
model = nn.MLP([30, 32, 6])
nn.train(model, (Xtr - mu) / sd, ytr, epochs=utils.epochs(60, 5))
print(f"  test accuracy: {model.accuracy((Xte - mu) / sd, yte):.3f}")
np.savez(OUT / "gesture_model.npz", mu=mu, sd=sd, n_layers=len(model.W),
         **{f"W{i}": w for i, w in enumerate(model.W)}, **{f"b{i}": b for i, b in enumerate(model.b)})

# %% 2. Start the "cloud" server
utils.header(f"2. Start the server (extra network delay {DELAY_MS} ms)")
env = dict(os.environ, NETWORK_DELAY_MS=str(DELAY_MS))
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--port", str(PORT),
                           "--log-level", "warning"], cwd=HERE, env=env)
url = f"http://127.0.0.1:{PORT}/predict"
for _ in range(100):
    try:
        requests.post(url, json={"samples": G[0].tolist()}, timeout=2)
        break
    except requests.ConnectionError:
        time.sleep(0.1)
print(f"  server ready at {url}")

# %% 3. Time decisions on the device and in the cloud
utils.header("3. Time per decision")


def on_device(window):
    x = (F.imu_features(window) - mu) / sd
    return int(model.forward(x[None])[0].argmax())


def in_cloud(window):
    r = requests.post(url, json={"samples": window.tolist()}, timeout=5)
    return r.json()["gesture"]


try:
    windows = G[:N_CALLS]
    t_dev = utils.timeit(on_device, windows[0], repeats=N_CALLS)
    t_cloud = utils.timeit(in_cloud, windows[0], repeats=N_CALLS, warmup=2)
    agree = np.mean([on_device(w) == in_cloud(w) for w in windows[:20]])
finally:
    server.terminate()
    server.wait()

# %% 4. Count the bytes
utils.header("4. Bytes per decision and per day")
raw_json = len(json.dumps({"samples": G[0].tolist()}).encode())
raw_binary = G[0].size * 2                 # 600 values as int16, the smallest raw format
feature_bytes = 30 * 4                     # 30 float32 features
decision_bytes = 1                         # one gesture number
per_day = 24 * 3600 / 2                    # one 2-second window after another, all day
rows = [
    ["raw window as JSON", raw_json, raw_json * per_day / 1e6],
    ["raw window as int16", raw_binary, raw_binary * per_day / 1e6],
    ["30 features (float32)", feature_bytes, feature_bytes * per_day / 1e6],
    ["decision only", decision_bytes, decision_bytes * per_day / 1e6],
]
utils.table(rows, ["what leaves the device", "bytes per window", "MB per day"])

utils.header("Summary")
utils.table([["on the device", t_dev], ["in the cloud", t_cloud]], ["where", "median ms per decision"])
print(f"  device and cloud agree on {agree:.0%} of windows")
print(f"  the cloud is about {t_cloud / t_dev:.0f}x slower per decision with a {DELAY_MS} ms network")
