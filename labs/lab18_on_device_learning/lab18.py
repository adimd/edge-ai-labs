# %% [markdown]
# # Lab 18: Learning on the device
# A user teaches the doorbell a gesture it has never seen ("circle") with a few examples.
# Compare nearest-centroid learning and last-layer retraining, and what each costs in memory.
#   python labs/lab18_on_device_learning/lab18.py               (laptop, and --native to check the C code)
#   python labs/lab18_on_device_learning/lab18.py --port <PORT>  (learn and predict on the board)

# %% Setup
import argparse
import pathlib
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import board, data, features as F, nn, utils  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = utils.results_dir(__file__)
p = argparse.ArgumentParser()
p.add_argument("--port")
p.add_argument("--native", action="store_true")
args, _ = p.parse_known_args()

NEW = data.GESTURES.index("circle")
OLD = [k for k in range(6) if k != NEW]

# %% 1. A gesture model trained on five gestures only (made in the factory)
utils.header("1. Factory model: knows 5 gestures, not 'circle'")
G, y = data.make_gesture_dataset(40 if utils.FAST else 100, noise=0.6)
X = F.imu_feature_batch(G)
Xtr, ytr, Xte, yte = data.split(X, y)
mu, sd = Xtr[np.isin(ytr, OLD)].mean(0), Xtr[np.isin(ytr, OLD)].std(0) + 1e-6
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
remap = {k: i for i, k in enumerate(OLD)}
old_tr = np.isin(ytr, OLD)
factory = nn.MLP([30, 32, 5])
nn.train(factory, Xtr[old_tr], np.array([remap[v] for v in ytr[old_tr]]), epochs=utils.epochs(60, 3))


def embed(Xb):
    """The frozen part of the model: input -> 32 hidden values."""
    return np.maximum(Xb @ factory.W[0] + factory.b[0], 0)


E_tr, E_te = embed(Xtr), embed(Xte)
old_te = np.isin(yte, OLD)
print(f"  accuracy on the 5 known gestures: "
      f"{np.mean(factory.predict(Xte[old_te]) == np.array([remap[v] for v in yte[old_te]])):.3f}")
print("  every 'circle' in the test set is called something else: it is not in the model")


# %% 2. Teach it 'circle' with k examples
def nearest_centroid(k, rng):
    new_idx = rng.choice(np.where(ytr == NEW)[0], k, replace=False)
    cents = {c: E_tr[ytr == c].mean(0) for c in OLD}              # stored in the factory
    cents[NEW] = E_tr[new_idx].mean(0)                            # learned on the device
    keys = list(cents)
    C = np.stack([cents[c] for c in keys])
    pred = np.array(keys)[((E_te[:, None, :] - C[None]) ** 2).sum(2).argmin(1)]
    return pred, new_idx, cents


def last_layer(k, rng, stored_per_class):
    new_idx = rng.choice(np.where(ytr == NEW)[0], k, replace=False)
    keep = [new_idx] + [rng.choice(np.where(ytr == c)[0], stored_per_class, replace=False) for c in OLD]
    idx = np.concatenate(keep)
    head = nn.MLP([32, 6], seed=int(rng.integers(1000)))          # new last layer, 6 outputs
    nn.train(head, E_tr[idx], ytr[idx], epochs=utils.epochs(100, 5), lr=1e-2)
    return head.predict(E_te)


utils.header("2. Teach 'circle' with k examples (mean of 5 tries)")
rows = []
curves = {"nearest centroid": [], "last layer, 5 stored per old class": []}
KS = [1, 3, 5, 10, 20]
for k in KS:
    r_nc, r_ll, r_new_nc, r_new_ll = [], [], [], []
    for t in range(5):
        rng = np.random.default_rng(t)
        pred, _, _ = nearest_centroid(k, rng)
        r_nc.append(np.mean(pred == yte))
        r_new_nc.append(np.mean(pred[yte == NEW] == NEW))
        pred = last_layer(k, rng, 5)
        r_ll.append(np.mean(pred == yte))
        r_new_ll.append(np.mean(pred[yte == NEW] == NEW))
    curves["nearest centroid"].append(np.mean(r_nc))
    curves["last layer, 5 stored per old class"].append(np.mean(r_ll))
    rows.append([k, np.mean(r_nc), np.mean(r_new_nc), np.mean(r_ll), np.mean(r_new_ll)])
utils.table(rows, ["examples of 'circle'", "centroid: all 6", "centroid: circle",
                   "last layer: all 6", "last layer: circle"])

full = nn.MLP([30, 32, 6])
nn.train(full, Xtr, ytr, epochs=utils.epochs(60, 3))
print(f"\n  for comparison, retraining everything on the laptop with all data: {full.accuracy(Xte, yte):.3f}")

fig, ax = plt.subplots(figsize=(6, 3.8))
for name, c in curves.items():
    ax.plot(KS, c, "o-", label=name)
ax.set(xscale="log", xlabel="examples of the new gesture", ylabel="accuracy on all 6 gestures",
       title="Learning a new gesture on the device")
ax.legend()
utils.save_fig(fig, OUT / "few_shot.png")

# %% 3. Memory budget on the device (float32)
utils.header("3. Memory each method needs on the device (float32, 4 bytes)")
D, C, K, S = 32, 6, 5, 5
nc_bytes = C * D * 4 + C * 4
ll_params = D * C + C
ll_bytes = ll_params * 4 * 3 + (K + S * 5) * D * 4 + D * 4 * 2
full_params = 30 * 32 + 32 + 32 * C + C
full_bytes = full_params * 4 * 3 + (K + S * 5) * 600 * 4 + (K + S * 5) * (30 + 32 + C) * 4
utils.table([["nearest centroid", "6 sums + 6 counts", nc_bytes],
             ["last layer (SGD with momentum)", f"{ll_params} weights x 3 copies + {K + S * 5} stored features", ll_bytes],
             ["whole network (for contrast)", f"{full_params} weights x 3 + {K + S * 5} raw windows + activations",
              full_bytes]],
            ["method", "what is kept", "bytes"])
print("  weights, gradients and momentum are 3 copies; stored features let old classes not be forgotten.")

# %% 4. The same learner in C (laptop or board)
rng = np.random.default_rng(0)
_, new_idx, _ = nearest_centroid(5, rng)
lines = []
for c in OLD:                                         # the factory's examples (a few per class)
    for i in np.where(ytr == c)[0][:20]:
        lines.append(f"ADD {c} " + " ".join(f"{v:.6f}" for v in E_tr[i]))
for i in new_idx:
    lines.append(f"ADD {NEW} " + " ".join(f"{v:.6f}" for v in E_tr[i]))
preds_lines = ["PRED " + " ".join(f"{v:.6f}" for v in e) for e in E_te]
# Python reference for exactly these examples
cents = {}
for ln in lines:
    f = ln.split()
    cents.setdefault(int(f[1]), []).append(np.array(f[2:], float))
keys = sorted(cents)
Cm = np.stack([np.mean(cents[k], 0) for k in keys])
py_pred = np.array(keys)[((E_te[:, None, :] - Cm[None]) ** 2).sum(2).argmin(1)]

if args.native:
    utils.header("4a. centroid.h compiled on this laptop")
    if shutil.which("gcc") is None:
        print("  gcc not found: skip this step.")
    else:
        exe = OUT / "centroid_native"
        subprocess.run(["gcc", "-O2", "-I", str(HERE / "centroid_learner"),
                        str(HERE / "native" / "centroid_native.c"), "-o", str(exe)], check=True)
        cmds = OUT / "commands.txt"
        cmds.write_text("\n".join(lines + preds_lines) + "\n")
        c_pred = np.array(subprocess.run([str(exe), str(cmds)], capture_output=True, text=True,
                                         check=True).stdout.split(), int)
        print(f"  same answer as Python on {np.mean(c_pred == py_pred):.1%} of test windows; "
              f"accuracy {np.mean(c_pred == yte):.3f}")

if args.port:
    utils.header("4b. Learning on the board")
    s = board.open_port(args.port)
    board.command(s, "RESET")
    for ln in lines:
        board.command(s, ln)
    for ln in board.command(s, "INFO"):
        print(" ", ln)
    b_pred = np.array([int(board.command(s, ln)[0].split()[1]) for ln in preds_lines])
    s.close()
    print(f"  board vs Python: same answer on {np.mean(b_pred == py_pred):.1%}; board accuracy {np.mean(b_pred == yte):.3f}")
