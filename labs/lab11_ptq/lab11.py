# %% [markdown]
# # Lab 11: Post-training quantisation (PTQ) and integer-only inference
# Quantise a trained word model without retraining. Run it with int8 weights and
# activations and int32 sums only, sweep the bit width, and export it for the board.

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

# %% 1. A trained float model
utils.header("1. Train the float32 word model (637-64-32-6)")
audio, y, g = data.make_word_dataset(20 if utils.FAST else 80, seed=4, snr_db=0)
X = F.mfcc_batch(audio)
Xtr, ytr, Xte, yte = data.split(X, y)
Xtr, Xte = F.standardise(Xtr, Xte)
model = nn.MLP([637, 64, 32, 6])
nn.train(model, Xtr, ytr, epochs=utils.epochs(40, 3))
float_acc = model.accuracy(Xte, yte)
print(f"  float32 test accuracy {float_acc:.3f}, size {model.n_params() * 4:,} bytes")

# %% 2. Calibration: measure the range of every activation
utils.header("2. Calibration on 100 training examples")
qm = quant.QuantizedMLP.from_float(model, Xtr[:100])
rows = [["input", qm.input_scale, qm.input_zp]]
for i, L in enumerate(qm.layers[:-1]):
    rows.append([f"after layer {i} (ReLU)", L["s_out"], L["z_out"]])
utils.table(rows, ["activation", "scale", "zero point"])

# %% 3. Look inside one integer layer
utils.header("3. One output of layer 0, step by step, in integers only")
x0 = Xte[:1]
q_in = qm.quantize_input(x0).astype(np.int64)
L = qm.layers[0]
j = int(np.argmax(x0 @ model.W[0] + model.b[0]))      # the most active neuron for this clip
acc = int(((q_in - L["z_in"]) @ L["Wq"][:, j].astype(np.int64))[0] + L["bq"][j])
m0, rs = int(L["m0"][j]), int(L["rshift"][j])
out = int(quant.apply_multiplier(np.array([acc]), m0, rs)[0]) + L["z_out"]
out = max(min(out, 127), L["z_out"])
real_float = max(float((x0 @ model.W[0][:, j])[0] + model.b[0][j]), 0)
print(f"  int32 sum (637 int8 x int8 products + int32 bias) = {acc}")
print(f"  rescale: M = s_in x s_w / s_out = {L['s_in'] * L['s_w'][j] / L['s_out']:.8f}"
      f" ~ {m0} / 2^{rs}")
print(f"  int8 output = {out}  ->  means {L['s_out'] * (out - L['z_out']):.4f}; the float model gives {real_float:.4f}")

# %% 4. Whole model: integer vs float
utils.header("4. Integer-only model vs float model")
logits_f = model.forward(Xte)
logits_q = qm.forward_int(Xte)
agree = np.mean(logits_f.argmax(1) == logits_q.argmax(1))
print(f"  int8 accuracy {qm.accuracy(Xte, yte):.3f} (float {float_acc:.3f}); same answer on {agree:.1%} of clips")
print(f"  size {qm.size_bytes():,} bytes vs {model.n_params() * 4:,} bytes in float32")

# %% 5. Bit sweep, per-tensor and per-channel
utils.header("5. How few bits can the weights have?")
rows = []
res = {"per-channel": [], "per-tensor": []}
BITS = [8, 6, 5, 4, 3, 2]
for b in BITS:
    for mode, pc in [("per-channel", True), ("per-tensor", False)]:
        q = quant.QuantizedMLP.from_float(model, Xtr[:100], w_bits=b, per_channel=pc)
        res[mode].append(q.accuracy(Xte, yte))
    rows.append([b, res["per-channel"][-1], res["per-tensor"][-1],
                 quant.QuantizedMLP.from_float(model, Xtr[:100], w_bits=b).size_bytes()])
utils.table(rows, ["weight bits", "accuracy per-channel", "accuracy per-tensor", "bytes (packed)"])

fig, ax = plt.subplots(figsize=(6, 3.8))
for mode, accs in res.items():
    ax.plot(BITS, accs, "o-", label=mode)
ax.axhline(float_acc, ls="--", color="gray", label="float32")
ax.set(xlabel="weight bits", ylabel="test accuracy", title="Post-training quantisation of the word model")
ax.invert_xaxis()
ax.legend()
utils.save_fig(fig, OUT / "ptq_bits.png")

# %% 6. Calibration set size
utils.header("6. How much calibration data is needed?")
rows = []
for n in [1, 5, 20, 100, len(Xtr)]:
    q = quant.QuantizedMLP.from_float(model, Xtr[:n])
    rows.append([n, q.accuracy(Xte, yte), float(np.abs(q.forward_int(Xte) - logits_f).mean())])
utils.table(rows, ["calibration examples", "int8 accuracy", "mean logit error vs float"])
print("  Too little calibration data underestimates the ranges, so activations get clipped.")

# %% 7. Export for the board (used in Lab 17)
path = quant.export_c_header(qm, OUT / "word_model_int8.h", "word")
np.savez(OUT / "word_test_set.npz", X=Xte, y=yte)
print(f"\n  exported {path.name} ({path.stat().st_size:,} bytes of C source)")
