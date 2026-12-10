# %% [markdown]
# # Lab 19: Federated learning and drift
# 1. Ten simulated devices learn one shared model without sending their data (FedAvg).
# 2. A deployed model watches its own inputs and confidence to notice when the world changes.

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
SIZES = [64, 32, 10]
N_CLIENTS = 10
ROUNDS = utils.epochs(30, 3)
LOCAL_EPOCHS = 2

# %% 1. Split the data across devices
utils.header("1. Ten devices, each with its own data")
Xtr, ytr, Xv, yv, Xte, yte = data.load_digits_split()
rng = np.random.default_rng(0)


def split_iid():
    idx = rng.permutation(len(Xtr))
    return np.array_split(idx, N_CLIENTS)


def split_non_iid():
    """Each device mostly sees two digits (like each home seeing its own visitors)."""
    parts = []
    for c in range(N_CLIENTS):
        a, b = c % 10, (c + 1) % 10
        mine = np.where(np.isin(ytr, [a, b]))[0]
        others = rng.choice(len(Xtr), 10, replace=False)     # a few of everything else
        parts.append(np.concatenate([rng.choice(mine, len(mine) // 2, replace=False), others]))
    return parts


splits = {"IID (every device sees every digit)": split_iid(), "non-IID (mostly two digits each)": split_non_iid()}
for name, parts in splits.items():
    print(f"  {name}: {[len(p) for p in parts]} examples per device")


# %% 2. FedAvg
def fedavg(parts, rounds, local_epochs, frac=1.0, seed=0):
    r = np.random.default_rng(seed)
    glob = nn.MLP(SIZES, seed=seed)
    curve = []
    for rnd in range(rounds):
        chosen = r.choice(N_CLIENTS, max(1, int(frac * N_CLIENTS)), replace=False)
        Ws, bs, ns = [], [], []
        for c in chosen:
            local = glob.copy()                              # the device downloads the model
            nn.train(local, Xtr[parts[c]], ytr[parts[c]], epochs=local_epochs, seed=rnd * 100 + int(c))
            Ws.append(local.W)
            bs.append(local.b)
            ns.append(len(parts[c]))                         # only weights go back, never data
        w = np.array(ns, float) / sum(ns)
        glob.W = [sum(wi * W[i] for wi, W in zip(w, Ws)).astype(np.float32) for i in range(len(SIZES) - 1)]
        glob.b = [sum(wi * b[i] for wi, b in zip(w, bs)).astype(np.float32) for i in range(len(SIZES) - 1)]
        curve.append(glob.accuracy(Xte, yte))
    return glob, curve


utils.header("2. Central training vs federated averaging")
central = nn.MLP(SIZES)
nn.train(central, Xtr, ytr, epochs=ROUNDS * LOCAL_EPOCHS)
rows = [["central (all data on one server)", central.accuracy(Xte, yte), "-"]]
curves = {}
for name, parts in splits.items():
    alone = []
    for c in range(N_CLIENTS):
        m = nn.MLP(SIZES, seed=c)
        nn.train(m, Xtr[parts[c]], ytr[parts[c]], epochs=ROUNDS * LOCAL_EPOCHS)
        alone.append(m.accuracy(Xte, yte))
    g, curve = fedavg(parts, ROUNDS, LOCAL_EPOCHS)
    curves[name] = curve
    rows.append([f"each device alone, {name}", float(np.mean(alone)), "-"])
    rows.append([f"FedAvg, {name}", curve[-1], ROUNDS])
utils.table(rows, ["training", "test accuracy", "rounds"])

params = nn.MLP(SIZES).n_params()
per_round = 2 * N_CLIENTS * params * 4
print(f"\n  each round moves {per_round:,} bytes ({N_CLIENTS} devices x model down and up, float32);"
      f" {ROUNDS} rounds = {per_round * ROUNDS / 1e6:.1f} MB")
print(f"  sending the raw training images once instead: {Xtr.size:,} bytes at 1 byte per pixel")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for name, c in curves.items():
    ax.plot(range(1, len(c) + 1), c, label=name)
ax.axhline(central.accuracy(Xte, yte), ls="--", color="gray", label="central")
ax.set(xlabel="round", ylabel="test accuracy", title="Federated averaging")
ax.legend(fontsize=8)
utils.save_fig(fig, OUT / "fedavg.png")

# %% 3. Drift: notice when the inputs change
utils.header("3. Drift detection on a stream of gestures")
G, yg = data.make_gesture_dataset(40 if utils.FAST else 100, noise=0.3, seed=1)
Xg = F.imu_feature_batch(G)
a, b, c, d = data.split(Xg, yg)
mu, sd = a.mean(0), a.std(0) + 1e-6
model = nn.MLP([30, 32, 6])
nn.train(model, (a - mu) / sd, b, epochs=utils.epochs(60, 3))

# a day of windows: the first half normal, then the sensor is remounted and reads 1.6x (a gain change)
stream_G, stream_y = data.make_gesture_dataset(40 if utils.FAST else 100, noise=0.3, seed=7)
half = len(stream_G) // 2
stream_G = stream_G.copy()
stream_G[half:, :, :3] = (stream_G[half:, :, :3] - [0, 0, 1]) * 1.6 + [0, 0, 1]   # accelerometer gain drift
Z = (F.imu_feature_batch(stream_G) - mu) / sd
probs = nn.softmax(model.forward(Z))
correct = probs.argmax(1) == stream_y

WIN = 30
ref_feat = (a - mu) / sd
ref_conf = nn.softmax(model.forward(ref_feat)).max(1)
# what a normal window's mean confidence looks like: 500 random windows of training data
boot = [rng.choice(ref_conf, WIN).mean() for _ in range(500)]
conf_limit = np.percentile(boot, 1)                                   # alarm below the 1st percentile
rows = []
for start in range(0, len(Z) - WIN + 1, WIN):
    w = slice(start, start + WIN)
    conf = probs[w].max(1).mean()
    z_feat = np.abs(Z[w].mean(0)) / (ref_feat.std(0) / np.sqrt(WIN))     # z-score of each feature's mean
    rows.append([start, "after" if start >= half else "before", correct[w].mean(), conf,
                 "ALARM" if conf < conf_limit else "", z_feat.max(), "ALARM" if z_feat.max() > 4 else ""])
utils.table(rows, ["window start", "drift?", "accuracy (needs labels)", "mean confidence", "confidence alarm",
                   "largest feature z", "input alarm"])
print(f"  confidence alarm below {conf_limit:.4f}; input alarm when any feature's window mean has |z| > 4")
print("  Accuracy needs labels the device does not have; confidence and input statistics do not.")
