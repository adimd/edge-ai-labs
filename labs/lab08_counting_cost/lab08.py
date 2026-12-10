# %% [markdown]
# # Lab 8: Counting the cost
# Weights, multiply-accumulates (MACs) and activation memory, layer by layer.
# Then: why a depthwise separable convolution is so much cheaper than a standard one.

# %% Setup
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import cost, nn, utils  # noqa: E402

# %% 1. A dense model: count by formula, check against the real thing
utils.header("1. The word model 637-64-32-6")
sizes = [637, 64, 32, 6]
layers = [cost.dense(a, b) for a, b in zip(sizes[:-1], sizes[1:])]
utils.table([[f"dense {a}->{b}", L["weights"], L["macs"], L["out_values"]]
             for (a, b), L in zip(zip(sizes[:-1], sizes[1:]), layers)],
            ["layer", "weights (incl. bias)", "MACs", "output values"])
s = cost.summary(layers)
real = nn.MLP(sizes)
print(f"  total weights by formula {s['weights']:,}  |  counted in the real model {real.n_params():,}")
print(f"  float32: {s['weights'] * 4:,} bytes   int8: {s['weights']:,} bytes (plus a few scales)")

# %% 2. The worked example from the notes
utils.header("2. A 3x3 convolution, 16 -> 48 channels, 24x24 output")
c = cost.conv2d(24, 24, 16, 48, k=3, bias=False)
c2 = cost.conv2d(24, 24, 16, 32, k=3, bias=False)
utils.table([["48 output channels", c["weights"], c["macs"]],
             ["32 output channels (one third removed)", c2["weights"], c2["macs"]]],
            ["layer", "weights", "MACs"])

# %% 3. Standard vs depthwise separable, layer by layer
utils.header("3. A small keyword CNN on 49 x 40 log-mel input")


def cnn(separable):
    L = [cost.conv2d(49, 40, 1, 16, k=3)]                     # first layer: one input channel
    shapes = [(25, 20, 16, 32), (13, 10, 32, 64), (7, 5, 64, 64)]
    for h, w, ci, co in shapes:
        L += cost.depthwise_separable(h, w, ci, co) if separable else [cost.conv2d(h, w, ci, co)]
    L.append(cost.dense(64, 6))                                # after global average pooling
    return L


rows = []
for name, sep in [("standard 3x3", False), ("depthwise separable", True)]:
    s = cost.summary(cnn(sep))
    rows.append([name, s["weights"], s["macs"], s["largest_activation_bytes"] // 4])
utils.table(rows, ["blocks", "weights", "MACs", "largest activation (values)"])
print(f"  separable saves {1 - rows[1][2] / rows[0][2]:.0%} of the MACs and "
      f"{1 - rows[1][1] / rows[0][1]:.0%} of the weights")
print("  Theory: separable / standard = 1/c_out + 1/k^2  (k = 3, c_out = 64: about 0.13)")


# %% 4. Does the MAC count predict time? Run both in NumPy
utils.header("4. Time both on this laptop")


def conv_standard(x, w):           # x (H, W, Ci), w (3, 3, Ci, Co), 'same' padding, stride 1
    H, W, _ = x.shape
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    out = np.zeros((H, W, w.shape[3]), np.float32)
    for i in range(3):
        for j in range(3):
            out += xp[i:i + H, j:j + W, :] @ w[i, j]
    return out


def conv_separable(x, dw, pw):      # dw (3, 3, Ci), pw (Ci, Co)
    H, W, _ = x.shape
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    mid = np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            mid += xp[i:i + H, j:j + W, :] * dw[i, j]
    return mid @ pw


rng = np.random.default_rng(0)
x = rng.normal(size=(25, 20, 32)).astype(np.float32)
w = rng.normal(size=(3, 3, 32, 64)).astype(np.float32)
dw = rng.normal(size=(3, 3, 32)).astype(np.float32)
pw = rng.normal(size=(32, 64)).astype(np.float32)
t_std = utils.timeit(conv_standard, x, w, repeats=20)
t_sep = utils.timeit(conv_separable, x, dw, pw, repeats=20)
m_std = cost.conv2d(25, 20, 32, 64)["macs"]
m_sep = sum(L["macs"] for L in cost.depthwise_separable(25, 20, 32, 64))
utils.table([["standard", m_std, t_std], ["separable", m_sep, t_sep],
             ["ratio", m_sep / m_std, t_sep / t_std]], ["one 25x20 layer, 32 -> 64", "MACs", "ms"])
print("  The time ratio is usually not as good as the MAC ratio: depthwise work is harder to")
print("  vectorise and moves more memory per MAC. On an MCU, ESP-NN has kernels for both.")
