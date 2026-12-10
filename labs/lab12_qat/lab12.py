# %% [markdown]
# # Lab 12: Quantisation-aware training (QAT)
# Put the rounding inside training so the model learns weights that survive it.
# Compare with post-training quantisation at 2 and 3 bits.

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

# %% 1. The same float model as Lab 11
utils.header("1. Float32 word model")
audio, y, g = data.make_word_dataset(20 if utils.FAST else 80, seed=4, snr_db=0)
X = F.mfcc_batch(audio)
Xtr, ytr, Xte, yte = data.split(X, y)
Xtr, Xte = F.standardise(Xtr, Xte)
base = nn.MLP([637, 64, 32, 6])
nn.train(base, Xtr, ytr, epochs=utils.epochs(40, 3))
print(f"  float32 test accuracy {base.accuracy(Xte, yte):.3f}")


# %% 2. Fake quantisation with the straight-through estimator
# Forward pass: use quantised weights, so the loss sees the rounding error.
# Backward pass: pretend rounding was the identity (its true gradient is zero almost
# everywhere), and update the hidden float weights. edgelab.nn does this when
# model.weight_fn is set: the gradient w.r.t. the quantised weight is applied to W.
def qat(bits, per_channel, epochs):
    m = base.copy()
    m.weight_fn = lambda w: quant.fake_quant_symmetric(w, bits, per_channel)
    hist = nn.train(m, Xtr, ytr, epochs=epochs, lr=1e-3, X_val=Xte, y_val=yte)
    return m, [h[2] for h in hist]


utils.header("2. PTQ vs QAT")
EPOCHS = utils.epochs(25, 2)
rows, curves = [], {}
for bits, pc in [(3, False), (2, False), (2, True)]:
    name = f"{bits}-bit {'per-channel' if pc else 'per-tensor'}"
    ptq = quant.QuantizedMLP.from_float(base, Xtr[:100], w_bits=bits, per_channel=pc).accuracy(Xte, yte)
    m, curve = qat(bits, pc, EPOCHS)
    qat_int = quant.QuantizedMLP.from_float(m, Xtr[:100], w_bits=bits, per_channel=pc).accuracy(Xte, yte)
    curves[name] = [ptq] + curve
    rows.append([name, ptq, qat_int])
utils.table(rows, ["weights", "PTQ accuracy", "QAT accuracy (integer model)"])
print("  The QAT column is measured on the integer-only model, as it would run on the board.")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for name, c in curves.items():
    ax.plot(range(len(c)), c, "o-", ms=3, label=name)
ax.set(xlabel="QAT epoch (0 = PTQ, no retraining)", ylabel="test accuracy",
       title="Training with the rounding in place recovers accuracy")
ax.legend()
utils.save_fig(fig, OUT / "qat_recovery.png")

# %% 3. What did QAT change?
utils.header("3. What did QAT change in the 2-bit weights?")
m, _ = qat(2, True, EPOCHS)
for i in range(3):
    lv_ptq = np.sign(quant.fake_quant_symmetric(base.W[i], 2, True))
    lv_qat = np.sign(m.effective_weight(i))
    moved = np.mean(lv_ptq != lv_qat)
    print(f"  layer {i}: {moved:.1%} of weights moved to a different level (-1, 0 or +1);"
          f" {np.mean(lv_qat == 0):.0%} are now zero")
print("  2-bit symmetric weights are ternary: each weight is -s, 0 or +s for its channel.")
print("  QAT moves only a small share of them, but it picks the ones that matter.")
