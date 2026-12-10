# %% [markdown]
# # Lab 15: Putting it together
# 1. Weight clustering: share a few values among many weights.
# 2. One pipeline: distil -> prune (structured) -> quantise, with one table of
#    size, MACs and accuracy after each step.

# %% Setup
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, features as F, nn, quant, utils  # noqa: E402

OUT = utils.results_dir(__file__)
E = utils.epochs(40, 3)

utils.header("Data: noisy words (SNR -3 dB)")
audio, y, g = data.make_word_dataset(20 if utils.FAST else 80, seed=5, snr_db=-3)
X = F.mfcc_batch(audio)
Xtr, ytr, Xte, yte = data.split(X, y)
Xtr, Xte = F.standardise(Xtr, Xte)
print(f"  {len(Xtr)} training and {len(Xte)} test clips")


# %% 1. Weight clustering
def kmeans_1d(w, k, iters=25):
    """Lloyd's algorithm on a flat array; centres start spread over the quantiles."""
    c = np.quantile(w, np.linspace(0, 1, k))
    for _ in range(iters):
        idx = np.abs(w[:, None] - c[None, :]).argmin(1)
        for j in range(k):
            if np.any(idx == j):
                c[j] = w[idx == j].mean()
    return c, idx


utils.header("1. Weight clustering: k shared values per layer")
ref = nn.MLP([637, 64, 32, 6])
nn.train(ref, Xtr, ytr, epochs=E)
rows = [["float32 (no clustering)", 32, ref.macs() * 4, ref.accuracy(Xte, yte)]]
for k in [32, 16, 8, 4, 2]:
    m = ref.copy()
    for i in range(3):
        c, idx = kmeans_1d(m.W[i].ravel(), k)
        m.W[i] = c[idx].reshape(m.W[i].shape).astype(np.float32)
    bits = int(np.log2(k))
    nbytes = int(np.ceil(ref.macs() * bits / 8)) + 3 * k * 4        # indices + one codebook per layer
    rows.append([f"k = {k}", bits, nbytes, m.accuracy(Xte, yte)])
utils.table(rows, ["weights", "bits per weight", "weight bytes", "test accuracy"])
print("  Clustering saves storage, not compute: each index is looked up and multiplied as usual.")


# %% 2. The pipeline
def record(stage, model, acc, nbytes, note=""):
    stages.append([stage, model.sizes[1:-1], model.n_params(), model.macs(), nbytes, acc, note])


stages = []
utils.header("2. Pipeline: teacher -> distilled student -> structured pruning -> int8")

teacher = nn.MLP([637, 256, 128, 6])
nn.train(teacher, Xtr, ytr, epochs=E)
record("0. teacher (float32)", teacher, teacher.accuracy(Xte, yte), teacher.n_params() * 4)

student = nn.MLP([637, 32, 16, 6])
nn.train(student, Xtr, ytr, epochs=E, teacher_logits=teacher.forward(Xtr), T=4, alpha=0.5)
record("1. distilled student (float32)", student, student.accuracy(Xte, yte), student.n_params() * 4)

score = np.linalg.norm(student.W[0], axis=0) * np.linalg.norm(student.W[1], axis=1)
keep = np.sort(np.argsort(score)[-20:])                       # keep 20 of 32 neurons
pruned = nn.MLP([637, 20, 16, 6])
pruned.W = [student.W[0][:, keep].copy(), student.W[1][keep].copy(), student.W[2].copy()]
pruned.b = [student.b[0][keep].copy(), student.b[1].copy(), student.b[2].copy()]
nn.train(pruned, Xtr, ytr, epochs=utils.epochs(15, 1), lr=1e-3)
record("2. + structured pruning, fine-tuned", pruned, pruned.accuracy(Xte, yte), pruned.n_params() * 4)

q8 = quant.QuantizedMLP.from_float(pruned, Xtr[:100], w_bits=8)
record("3. + int8 PTQ (integer only)", pruned, q8.accuracy(Xte, yte), q8.size_bytes())

qat = pruned.copy()
qat.weight_fn = lambda w: quant.fake_quant_symmetric(w, 4, True)
nn.train(qat, Xtr, ytr, epochs=utils.epochs(15, 1), lr=1e-3)
q4 = quant.QuantizedMLP.from_float(qat, Xtr[:100], w_bits=4)
record("4. or 4-bit QAT (integer only)", qat, q4.accuracy(Xte, yte), q4.size_bytes(), "weights packed 2 per byte")

utils.table(stages, ["stage", "hidden layers", "weights", "MACs", "bytes", "test accuracy", "note"])
print(f"\n  teacher -> final int8: {stages[0][4] / stages[3][4]:.0f}x smaller, "
      f"{stages[0][3] / stages[3][3]:.0f}x fewer MACs, accuracy {stages[0][5]:.3f} -> {stages[3][5]:.3f}")

fig, ax = plt.subplots(figsize=(6.5, 4))
for s in stages:
    ax.scatter(s[4] / 1000, s[5], s=40)
    ax.annotate(s[0], (s[4] / 1000, s[5]), fontsize=7, xytext=(4, -10), textcoords="offset points")
ax.set_xscale("log")
ax.set(xlabel="model size (KB, log scale)", ylabel="test accuracy", title="Each step of the pipeline")
utils.save_fig(fig, OUT / "pipeline.png")
quant.export_c_header(q8, OUT / "word_small_int8.h", "word")
print("  exported results/word_small_int8.h for Lab 17")
