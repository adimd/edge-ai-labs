# %% [markdown]
# # Lab 9: Folding and factorising
# 1. Fold batch normalisation (and input standardisation) into the layer before it.
# 2. Split a big dense layer into two thin ones with the SVD (low-rank factorisation).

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
rng = np.random.default_rng(0)

# %% 1. Batch-norm folding
utils.header("1. Fold batch normalisation into a dense layer")
x = rng.normal(size=(200, 32)).astype(np.float32)
W = rng.normal(0, 0.3, (32, 16)).astype(np.float32)
b = rng.normal(0, 0.1, 16).astype(np.float32)
z = x @ W + b
mean, var = z.mean(0), z.var(0)                      # running statistics after training
gamma, beta, eps = rng.uniform(0.5, 1.5, 16), rng.normal(0, 0.2, 16), 1e-5

bn_out = gamma * (z - mean) / np.sqrt(var + eps) + beta            # two steps at run time
k = gamma / np.sqrt(var + eps)
W_fold = W * k                                                      # scale each output column
b_fold = (b - mean) * k + beta
fold_out = x @ W_fold + b_fold                                      # one step

print(f"  largest difference after folding: {np.abs(bn_out - fold_out).max():.2e}")
print("  per input, batch norm cost 16 x (subtract, divide, multiply, add); folded it costs nothing")

# %% 2. Fold input standardisation into the first layer of the word model
utils.header("2. Fold (x - mean) / std into the first layer")
audio, y, g = data.make_word_dataset(20 if utils.FAST else 60, seed=2)
X = F.mfcc_batch(audio)
tr = np.arange(len(y)) >= len(y) // 4
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
model = nn.MLP([637, 64, 32, 6])
nn.train(model, (X[tr] - mu) / sd, y[tr], epochs=utils.epochs(40, 3))
acc = model.accuracy((X[~tr] - mu) / sd, y[~tr])

folded = model.copy()
folded.W[0] = (model.W[0] / sd[:, None]).astype(np.float32)        # divide each input row by its std
folded.b[0] = (model.b[0] - (mu / sd) @ model.W[0]).astype(np.float32)
diff = np.abs(folded.forward(X[~tr]) - model.forward((X[~tr] - mu) / sd)).max()
print(f"  accuracy with standardisation {acc:.3f}, folded model on raw MFCC {folded.accuracy(X[~tr], y[~tr]):.3f}")
print(f"  largest difference in the logits: {diff:.2e}  -> the board can skip 637 subtractions and divisions")

# %% 3. Low-rank factorisation of the first layer (637 x 64)
utils.header("3. Low-rank factorisation: W (637 x 64) ~ A (637 x r) @ B (r x 64)")
U, S, Vt = np.linalg.svd(folded.W[0], full_matrices=False)
print(f"  share of the 'energy' (sum of squared singular values) in the first 8: {np.sum(S[:8]**2) / np.sum(S**2):.0%}")
rows = []
for r in [64, 32, 16, 8, 4, 2]:
    A = U[:, :r] * S[:r]
    B = Vt[:r]
    m = folded.copy()
    m.W[0] = (A @ B).astype(np.float32)                  # same function as two thin layers
    params = r * (637 + 64)
    rows.append([r, params, params / (637 * 64), m.accuracy(X[~tr], y[~tr])])
utils.table(rows, ["rank r", "weights in A and B", "vs original 40,768", "test accuracy"])
print("  It pays only when r * (637 + 64) < 637 * 64, i.e. r < 58.")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.semilogy(S, "o-", ms=3)
ax.set(title="Singular values of the first layer", xlabel="index", ylabel="value (log)")
utils.save_fig(fig, OUT / "singular_values.png")
