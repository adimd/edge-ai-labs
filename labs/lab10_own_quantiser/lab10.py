# %% [markdown]
# # Lab 10: Your own quantiser
# Write int8 quantisation from scratch: scale, zero point, quantise, dequantise.
# Then compare per-tensor and per-channel scales, and see how bits and clipping change the error.

# %% Setup
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import quant, utils  # noqa: E402

OUT = utils.results_dir(__file__)


# %% 1. Symmetric quantisation (for weights)
def sym_quant(w, bits=8):
    qmax = 2 ** (bits - 1) - 1                      # 127 for 8 bits
    scale = np.max(np.abs(w)) / qmax                # the largest |w| maps to 127
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(int)
    return q, scale


utils.header("1. Symmetric int8: the worked example from the notes")
w = np.array([-0.62, 0.15, 0.40, -0.05, 0.31])
q, S = sym_quant(w)
back = q * S
utils.table([[a, b, c, abs(a - c)] for a, b, c in zip(w, q, back)], ["weight", "int8", "recovered", "error"])
print(f"  scale S = {S:.6f}, largest error {np.abs(w - back).max():.6f}, S/2 = {S / 2:.6f}")
assert np.abs(w - back).max() <= S / 2 + 1e-12, "error must never exceed half a step"


# %% 2. Asymmetric quantisation (for activations)
def asym_params(lo, hi, bits=8):
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    lo, hi = min(lo, 0.0), max(hi, 0.0)             # real 0 must be representable
    scale = (hi - lo) / (qmax - qmin)
    zp = int(round(qmin - lo / scale))
    return scale, zp


utils.header("2. Asymmetric int8 for a ReLU activation in [0, 6]")
S, Z = asym_params(0.0, 6.0)
rows = []
for r in [0.0, 1.5, 6.0]:
    qv = int(np.clip(round(r / S) + Z, -128, 127))
    rows.append([r, qv, S * (qv - Z)])
utils.table(rows, ["real", "int8", "recovered"])
print(f"  scale {S:.6f}, zero point {Z}: real 0 is int8 {Z}, so all 256 codes cover [0, 6]")
print("  A symmetric scale would waste the 128 negative codes on values ReLU never makes.")

# check against the reference implementation used by later labs
assert np.isclose(S, quant.asymmetric_params(0, 6)[0]) and Z == quant.asymmetric_params(0, 6)[1]

# %% 3. Per-tensor vs per-channel scales
utils.header("3. One outlier channel: per-tensor vs per-channel")
rng = np.random.default_rng(0)
Wm = rng.normal(0, 0.05, (64, 16))                  # 64 inputs, 16 output channels
Wm[:, 3] *= 20                                      # channel 3 has much larger weights
per_tensor = quant.fake_quant_symmetric(Wm, 8, per_channel=False)
per_channel = quant.fake_quant_symmetric(Wm, 8, per_channel=True)
err_t = np.sqrt(((Wm - per_tensor) ** 2).mean(0) / (Wm ** 2).mean(0))
err_c = np.sqrt(((Wm - per_channel) ** 2).mean(0) / (Wm ** 2).mean(0))
print(f"  relative error averaged over channels: per-tensor {err_t.mean():.3%}, per-channel {err_c.mean():.3%}")
levels_t = np.mean([len(np.unique(per_tensor[:, c])) for c in range(16) if c != 3])
levels_c = np.mean([len(np.unique(per_channel[:, c])) for c in range(16) if c != 3])
print(f"  distinct int8 levels used by a normal channel: per-tensor {levels_t:.0f}, per-channel {levels_c:.0f}")
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(np.arange(16) - 0.2, err_t * 100, 0.4, label="one scale for the tensor")
ax.bar(np.arange(16) + 0.2, err_c * 100, 0.4, label="one scale per channel")
ax.set(xlabel="output channel", ylabel="relative error (%)", title="An outlier channel ruins a shared scale")
ax.legend()
utils.save_fig(fig, OUT / "per_tensor_vs_per_channel.png")

# %% 4. Bits vs error: about 6 dB per bit
utils.header("4. Signal-to-quantisation-noise ratio (SQNR) for 2 to 8 bits")
x = rng.normal(0, 1, 100_000)
rows = []
for bits in [8, 6, 4, 3, 2]:
    xq = quant.fake_quant_symmetric(x, bits, per_channel=False)
    sqnr = 10 * np.log10(np.mean(x ** 2) / np.mean((x - xq) ** 2))
    rows.append([bits, 2 ** bits - 1, sqnr])
utils.table(rows, ["bits", "levels", "SQNR (dB)"])
print("  Each extra bit halves the step and adds about 6 dB.")

# %% 5. Clipping: do not let one outlier set the scale
utils.header("5. Clip the range at a percentile instead of the maximum")
acts = np.abs(rng.normal(0, 1, 50_000))             # most activations are small...
acts[:10] = rng.uniform(30, 50, 10)                 # ...but a handful of rare spikes
rows = []
for name, hi in [("max", acts.max()), ("99.99th percentile", np.percentile(acts, 99.99)),
                 ("99.9th percentile", np.percentile(acts, 99.9)), ("99th percentile", np.percentile(acts, 99)),
                 ("90th percentile", np.percentile(acts, 90))]:
    S, Z = quant.asymmetric_params(0, hi)
    back = quant.dequantize(quant.quantize(acts, S, Z), S, Z)
    err = (acts - back) ** 2
    rows.append([name, hi, S, err[10:].mean(), err.mean()])
utils.table(rows, ["range set by", "top of range", "scale", "MSE, ordinary values", "MSE, all values"])
print("  Clipping the spikes makes ordinary values far more precise, but the spikes are cut.")
print("  Which matters more depends on the model: calibration methods pick the point by")
print("  checking accuracy, not just one error number.")
