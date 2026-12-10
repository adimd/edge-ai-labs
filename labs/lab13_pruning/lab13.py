# %% [markdown]
# # Lab 13: Pruning
# Remove weights that matter least. One-shot vs iterative magnitude pruning,
# then structured pruning (whole neurons), and what each really saves on a device.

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

# %% 1. The float word model
utils.header("1. Float32 word model")
audio, y, g = data.make_word_dataset(20 if utils.FAST else 80, seed=4, snr_db=-3)
X = F.mfcc_batch(audio)
Xtr, ytr, Xte, yte = data.split(X, y)
Xtr, Xte = F.standardise(Xtr, Xte)
base = nn.MLP([637, 64, 32, 6])
nn.train(base, Xtr, ytr, epochs=utils.epochs(40, 3))
base_acc = base.accuracy(Xte, yte)
print(f"  test accuracy {base_acc:.3f}, {base.macs():,} weights")


# %% 2. Magnitude pruning: one shot, no retraining
def magnitude_masks(model, sparsity):
    """Global threshold: zero the smallest |w| across all layers."""
    allw = np.concatenate([np.abs(model.effective_weight(i)).ravel() for i in range(len(model.W))])
    thr = np.quantile(allw, sparsity)
    return [(np.abs(model.effective_weight(i)) > thr).astype(np.float32) for i in range(len(model.W))]


def sparsity_of(model):
    return 1 - sum(np.count_nonzero(model.effective_weight(i)) for i in range(len(model.W))) / model.macs()


utils.header("2. One-shot pruning (no fine-tuning)")
LEVELS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
one_shot = []
for s in LEVELS:
    m = base.copy()
    m.masks = magnitude_masks(m, s)
    one_shot.append(m.accuracy(Xte, yte))
utils.table([[s, a] for s, a in zip(LEVELS, one_shot)], ["sparsity", "accuracy"])

# %% 3. Iterative pruning with fine-tuning
utils.header("3. Iterative: remove 25% of the remaining weights, fine-tune, repeat")
m = base.copy()
iterative = []
for rnd in range(1, (4 if utils.FAST else 14) + 1):
    target = 1 - 0.75 ** rnd
    m.masks = magnitude_masks(m, target)
    for i in range(len(m.W)):
        m.W[i] *= m.masks[i]
    nn.train(m, Xtr, ytr, epochs=utils.epochs(5, 1), lr=1e-3, seed=rnd)
    iterative.append((sparsity_of(m), m.accuracy(Xte, yte)))
utils.table([[r + 1, s, a] for r, (s, a) in enumerate(iterative)], ["round", "sparsity", "accuracy"])
pruned = m

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(LEVELS, one_shot, "o-", label="one shot")
ax.plot(*zip(*iterative), "s-", label="iterative + fine-tune")
ax.axhline(base_acc, ls="--", color="gray", label="unpruned")
ax.set(xlabel="sparsity (share of weights removed)", ylabel="test accuracy", title="Magnitude pruning")
ax.legend()
utils.save_fig(fig, OUT / "pruning.png")

# %% 4. What does unstructured sparsity save on a device?
utils.header("4. Storage: dense int8 vs sparse (CSR) int8")
rows = []
for s, _ in iterative[::3] + [iterative[-1]]:
    nnz = int(round((1 - s) * base.macs()))
    dense = base.macs()                                  # 1 byte per weight, zeros included
    csr = nnz * (1 + 2) + sum(n_out + 1 for n_out in [64, 32, 6]) * 2   # value + uint16 index + row pointers
    rows.append([s, dense, csr, "sparse" if csr < dense else "dense"])
utils.table(rows, ["sparsity", "dense int8 bytes", "CSR int8 bytes", "smaller"])
print("  Each kept weight in CSR also needs its index, so sparse storage only wins above about 67%.")
print("  And a dense kernel still multiplies every zero: no speed-up without sparse kernels.")

# %% 5. Structured pruning: remove whole neurons of the first hidden layer
utils.header("5. Structured pruning: remove whole neurons, the matrices get smaller")


def remove_neurons(model, keep_n):
    """Keep the keep_n neurons of hidden layer 0 with the largest weight norms."""
    score = np.linalg.norm(model.W[0], axis=0) * np.linalg.norm(model.W[1], axis=1)
    keep = np.sort(np.argsort(score)[-keep_n:])
    small = nn.MLP([637, keep_n, 32, 6])
    small.W = [model.W[0][:, keep].copy(), model.W[1][keep, :].copy(), model.W[2].copy()]
    small.b = [model.b[0][keep].copy(), model.b[1].copy(), model.b[2].copy()]
    return small


rows = []
for keep_n in [64, 48, 32, 16, 8]:
    small = remove_neurons(base, keep_n)
    before = small.accuracy(Xte, yte)
    nn.train(small, Xtr, ytr, epochs=utils.epochs(10, 1), lr=1e-3)
    t = utils.timeit(small.forward, Xte[:1], repeats=200)
    rows.append([keep_n, small.macs(), small.macs() / base.macs(), before, small.accuracy(Xte, yte), t * 1000])
utils.table(rows, ["neurons kept", "MACs", "vs original", "accuracy, no fine-tune",
                   "accuracy, fine-tuned", "us per clip (laptop)"])
plain = pruned.copy()                               # same zeros, stored as ordinary dense matrices
plain.W = [pruned.effective_weight(i).copy() for i in range(len(pruned.W))]
plain.masks = [None] * len(plain.W)
t_dense_zero = utils.timeit(plain.forward, Xte[:1], repeats=200)
print(f"\n  the {sparsity_of(pruned):.0%}-sparse unstructured model still takes {t_dense_zero * 1000:.1f} us:"
      " a dense kernel multiplies its zeros.")
