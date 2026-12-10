# %% [markdown]
# # Lab 3: How numbers are stored
# float32, float16, bfloat16, fixed point (Q format) and int8, seen bit by bit.

# %% Setup
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, nn, utils  # noqa: E402

OUT = utils.results_dir(__file__)


# %% 1. The bits of a float32
def float32_bits(x):
    b = np.float32(x).view(np.uint32)
    s = f"{int(b):032b}"
    sign, exp, man = s[0], s[1:9], s[9:]
    e = int(exp, 2)
    return sign, exp, man, e - 127


utils.header("1. float32 = 1 sign bit, 8 exponent bits, 23 mantissa bits")
rows = []
for x in [1.0, -2.5, 0.1, 6.0, 1e-8]:
    sign, exp, man, e = float32_bits(x)
    rows.append([x, sign, exp, man[:10] + "...", e, f"{np.float32(x):.10g}"])
utils.table(rows, ["value", "sign", "exponent bits", "mantissa (first 10)", "2^e", "stored exactly as"])
print("  0.1 cannot be stored exactly: the stored value is the nearest float32.")


# %% 2. float16 and bfloat16
def to_bfloat16(x):
    """bfloat16 keeps float32's 8-bit exponent but only 7 mantissa bits (round to nearest even)."""
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    rounding = ((b >> 16) & 1) + 0x7FFF
    return ((b + rounding) >> 16 << 16).astype(np.uint32).view(np.float32)


utils.header("2. Half-size floats: float16 keeps precision, bfloat16 keeps range")
rows = []
for x in [0.1, 3.14159265, 1000.1, 70000.0, 1e-6, 1e-9]:
    with np.errstate(over="ignore"):
        f16 = np.float16(x)
    rows.append([x, f"{float(f16):.8g}", f"{float(to_bfloat16(x)):.8g}"])
utils.table(rows, ["float32 value", "as float16", "as bfloat16"])
print("  float16 overflows above 65504 and loses very small numbers; bfloat16 does not,")
print("  but it keeps only about 2 to 3 significant digits.")


# %% 3. Fixed point: Qm.n
def to_q(x, int_bits, frac_bits, total_bits=8):
    """Signed fixed point with frac_bits after the point, saturating at the ends."""
    step = 2.0 ** -frac_bits
    lo, hi = -(2 ** (total_bits - 1)), 2 ** (total_bits - 1) - 1
    q = np.clip(np.round(np.asarray(x) / step), lo, hi).astype(int)
    return q, q * step


utils.header("3. Fixed point in 8 bits: where you put the point decides range vs step")
rows = []
for int_bits, frac_bits in [(0, 7), (3, 4), (6, 1)]:
    step = 2.0 ** -frac_bits
    lo, hi = -128 * step, 127 * step
    q, back = to_q(0.3, int_bits, frac_bits)
    rows.append([f"Q{int_bits}.{frac_bits}", step, f"[{lo}, {hi}]", int(q), back])
utils.table(rows, ["format", "step", "range", "0.3 stored as", "which means"])

# %% 4. Why sums need 32 bits
utils.header("4. Adding up int8 products: overflow")
rng = np.random.default_rng(0)
a = rng.integers(60, 128, 64)        # a strong input (after ReLU, all positive)
w = rng.integers(40, 128, 64)        # weights that respond to it
exact = int(np.sum(a.astype(np.int64) * w))
in16 = int(np.sum((a * w).astype(np.int16), dtype=np.int16))
in32 = int(np.sum((a * w).astype(np.int32), dtype=np.int32))
utils.table([["exact", exact], ["int16 accumulator", in16], ["int32 accumulator", in32]],
            ["sum of 64 int8 x int8 products", "result"])
worst = 128 * 128 * 64
print(f"  worst case for 64 products: {worst:,}; int16 holds up to 32,767, int32 up to 2,147,483,647")
print(f"  so an int32 sum is safe for up to {2**31 // (128*128):,} products")

# %% 5. Storing a trained model's weights in each format
utils.header("5. Error and size when the weights of a trained model are stored in each format")
Xtr, ytr, Xv, yv, Xte, yte = data.load_digits_split()
m = nn.MLP([64, 64, 32, 10])
nn.train(m, Xtr, ytr, epochs=utils.epochs(30, 3))
W = np.concatenate([w.ravel() for w in m.W])
s8 = np.abs(W).max() / 127
formats = {
    "float32": (W, 4),
    "float16": (W.astype(np.float16).astype(np.float32), 2),
    "bfloat16": (to_bfloat16(W), 2),
    "Q0.7 (int8)": (to_q(W, 0, 7)[1], 1),
    "int8 with scale": (np.round(W / s8) * s8, 1),
}
rows, errs = [], {}
for name, (Wf, nbytes) in formats.items():
    err = np.abs(Wf - W)
    errs[name] = err
    rows.append([name, nbytes * W.size, float(err.max()), float(err.mean())])
utils.table(rows, ["format", "bytes for all weights", "largest error", "mean error"])
print(f"  weights lie in [{W.min():.2f}, {W.max():.2f}]: Q0.7 cannot hold values outside [-1, 0.99]")

fig, ax = plt.subplots(figsize=(7, 3.5))
names = list(errs)
ax.bar(names, [errs[n].max() for n in names], color="#4a7bd0")
ax.set_yscale("log")
ax.set_ylabel("largest error (log scale)")
ax.set_title("Storing the same weights in different formats")
utils.save_fig(fig, OUT / "format_errors.png")
