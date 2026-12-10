# %% [markdown]
# # Lab 7: Shrinking the input
# Fewer mel bands, fewer coefficients, fewer frames: how small can the word model's
# input get before accuracy falls? And the same question for motion: a lower sample rate.

# %% Setup
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, features as F, nn, utils  # noqa: E402

OUT = utils.results_dir(__file__)
N = 20 if utils.FAST else 60
audio, y, g = data.make_word_dataset(N, seed=1, snr_db=-3)   # a noisy street: try 10 and -6 too
tr_idx = np.arange(len(y)) >= len(y) // 4          # same split for every setting

# Settings to try: (name, frame length, hop, mel bands, coefficients). Add your own.
SETTINGS = [
    ("reference", 640, 320, 40, 13),
    ("20 mel bands", 640, 320, 20, 13),
    ("8 coefficients", 640, 320, 40, 8),
    ("hop 640 (25 frames)", 640, 640, 40, 13),
    ("hop 640, 20 mel, 8 coeff", 640, 640, 20, 8),
    ("hop 1280, 10 mel, 5 coeff", 1280, 1280, 10, 5),
]


def run(frame, hop, mels, coeff, seed=0):
    X = F.mfcc_batch(audio, frame_len=frame, hop=hop, n_mels=mels, n_mfcc=coeff,
                     n_fft=1024 if frame <= 1024 else 2048)
    Xtr, Xte = F.standardise(X[tr_idx], X[~tr_idx])
    m = nn.MLP([X.shape[1], 64, 32, 6], seed=seed)
    nn.train(m, Xtr, y[tr_idx], epochs=utils.epochs(40, 3), seed=seed)
    return X.shape[1], m.accuracy(Xte, y[~tr_idx]), m.macs()


# %% 1. Words
utils.header("1. Word model: input size vs accuracy")
rows = []
for name, frame, hop, mels, coeff in SETTINGS:
    n_in, acc, macs = run(frame, hop, mels, coeff)
    n_frames = 1 + (16000 - frame) // hop
    rows.append([name, n_frames, n_in, macs, macs / (rows[0][3] if rows else macs), acc])
utils.table(rows, ["setting", "frames", "inputs", "model MACs", "MACs vs reference", "test accuracy"])

fig, ax = plt.subplots(figsize=(6.5, 4))
for r in rows:
    ax.scatter(r[2], r[5], color="#4a7bd0")
    ax.annotate(r[0], (r[2], r[5]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set(xlabel="inputs to the model", ylabel="test accuracy", title="Smaller input, same accuracy?")
utils.save_fig(fig, OUT / "input_size_vs_accuracy.png")

# %% 2. Motion: a lower sample rate
utils.header("2. Gesture model: sample rate vs accuracy")
G, yg = data.make_gesture_dataset(40 if utils.FAST else 80, noise=0.25)
rows = []
for step, rate in [(1, 50), (2, 25), (5, 10), (10, 5)]:
    Gs = G[:, ::step, :]
    X = F.imu_feature_batch(Gs)
    a, b, c, d = data.split(X, yg)
    a, c = F.standardise(a, c)
    m = nn.MLP([30, 32, 6])
    nn.train(m, a, b, epochs=utils.epochs(60, 3))
    rows.append([rate, Gs.shape[1] * 6, Gs.shape[1] * 6 * 2, m.accuracy(c, d)])
utils.table(rows, ["sample rate (Hz)", "raw values per window", "bytes per window (int16)", "test accuracy"])
print("  A knock lasts about 40 ms: what happens to it at 10 Hz?")
