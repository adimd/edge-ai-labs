"""Reference quantisation code. Lab 10 builds this up step by step; later labs import it.

Conventions (the same as LiteRT / TensorFlow Lite int8):
- weights: symmetric, zero point 0, one scale per output channel (or one per tensor)
- activations: asymmetric int8 with a scale and a zero point, from calibration
- real value = scale * (q - zero_point)
- sums are kept in int32; the result is rescaled to int8 with a fixed-point multiplier
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- basics
def qrange(bits: int = 8, signed: bool = True):
    if signed:
        return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return 0, 2 ** bits - 1


def symmetric_scale(x, bits: int = 8, axis=None):
    """Scale so that max|x| maps to the largest positive integer (127 for 8 bits)."""
    qmax = 2 ** (bits - 1) - 1
    m = np.max(np.abs(x), axis=axis)
    return np.maximum(m, 1e-12) / qmax


def asymmetric_params(lo, hi, bits: int = 8):
    """Scale and zero point that map [lo, hi] onto the full signed integer range.

    The range is widened to include 0 so that real zero is exactly representable.
    """
    qmin, qmax = qrange(bits)
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    scale = max(hi - lo, 1e-12) / (qmax - qmin)
    zp = int(np.clip(round(qmin - lo / scale), qmin, qmax))
    return scale, zp


def quantize(x, scale, zp=0, bits: int = 8):
    qmin, qmax = qrange(bits)
    return np.clip(np.round(x / scale) + zp, qmin, qmax).astype(np.int32)


def dequantize(q, scale, zp=0):
    return scale * (q.astype(np.float64) - zp)


def fake_quant_symmetric(w, bits: int = 8, per_channel: bool = True):
    """Quantise then dequantise: the rounding error stays, the type stays float."""
    scale = symmetric_scale(w, bits, axis=0 if per_channel else None)
    return (np.clip(np.round(w / scale), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * scale).astype(w.dtype)


# --------------------------------------------------------------------------- fixed point
def quantize_multiplier(M: float):
    """Write a real multiplier 0 < M < 1 as m0 * 2^(-rshift), with m0 a 31-bit integer."""
    if M <= 0:
        return 0, 31
    mant, exp = np.frexp(M)                 # M = mant * 2^exp, 0.5 <= mant < 1
    m0 = int(round(mant * (1 << 31)))
    if m0 == (1 << 31):
        m0 //= 2
        exp += 1
    return m0, 31 - int(exp)


def apply_multiplier(acc, m0, rshift):
    """round(acc * m0 / 2^rshift) using only integer operations (int64)."""
    prod = acc.astype(np.int64) * np.asarray(m0, dtype=np.int64)
    rshift = np.asarray(rshift, dtype=np.int64)
    return ((prod + (np.int64(1) << (rshift - 1))) >> rshift).astype(np.int64)


# --------------------------------------------------------------------------- whole model
class QuantizedMLP:
    """An MLP that runs with int8 weights and activations and int32 sums only."""

    def __init__(self):
        self.layers = []

    @classmethod
    def from_float(cls, model, X_calib, w_bits: int = 8, per_channel: bool = True):
        """Post-training quantisation: weights from the model, activation ranges from data."""
        qm = cls()
        qm.w_bits = w_bits
        # calibration: record the range of the input and of each hidden activation
        a = X_calib
        ranges = [(a.min(), a.max())]
        for i in range(len(model.W) - 1):
            a = np.maximum(a @ model.effective_weight(i) + model.b[i], 0)
            ranges.append((0.0, a.max()))
        s_in, z_in = asymmetric_params(*ranges[0])
        qm.input_scale, qm.input_zp = s_in, z_in
        for i in range(len(model.W)):
            W = model.effective_weight(i).astype(np.float64)
            s_w = symmetric_scale(W, w_bits, axis=0 if per_channel else None)
            s_w = np.broadcast_to(s_w, (W.shape[1],)).copy()
            lim = 2 ** (w_bits - 1) - 1
            Wq = np.clip(np.round(W / s_w), -lim, lim).astype(np.int32)
            bq = np.round(model.b[i] / (s_in * s_w)).astype(np.int64)
            last = i == len(model.W) - 1
            layer = dict(Wq=Wq, bq=bq, s_w=s_w, s_in=s_in, z_in=z_in, last=last)
            if not last:
                s_out, z_out = asymmetric_params(*ranges[i + 1])
                mult = [quantize_multiplier(s_in * sw / s_out) for sw in s_w]
                layer.update(s_out=s_out, z_out=z_out,
                             m0=np.array([m for m, _ in mult], np.int64),
                             rshift=np.array([r for _, r in mult], np.int64))
                s_in, z_in = s_out, z_out
            qm.layers.append(layer)
        return qm

    def quantize_input(self, X):
        return quantize(X, self.input_scale, self.input_zp)

    def forward_int(self, X, return_ints: bool = False):
        """Integer-only inference. Returns real-valued logits (the last sums, rescaled)."""
        q = self.quantize_input(X).astype(np.int64)
        inner = [q]
        for L in self.layers:
            acc = (q - L["z_in"]) @ L["Wq"].astype(np.int64) + L["bq"]       # int32 range
            if L["last"]:
                logits = acc * (L["s_in"] * L["s_w"])
                return (logits, inner) if return_ints else logits
            q = apply_multiplier(acc, L["m0"], L["rshift"]) + L["z_out"]
            q = np.clip(q, max(L["z_out"], -128), 127)                       # ReLU + int8 clip
            inner.append(q)

    def predict(self, X):
        return self.forward_int(X).argmax(1)

    def accuracy(self, X, y):
        return float((self.predict(X) == y).mean())

    def size_bytes(self):
        """Weights packed at w_bits each, plus int32 biases and the per-channel scales."""
        total = 0
        for L in self.layers:
            total += L["Wq"].size * self.w_bits / 8 + L["bq"].size * 4 + L["s_w"].size * 4
        return int(np.ceil(total))


def export_c_header(qm: QuantizedMLP, path, name: str = "model"):
    """Write the quantised model as a C header for the ESP32-S3 sketches (Labs 17 and 18).

    Weights are stored as [out][in] so each output is one contiguous dot product.
    """
    lines = ["// Generated by edgelab.quant.export_c_header. Do not edit by hand.",
             "#pragma once", "#include <stdint.h>", "",
             f"#define {name.upper()}_N_LAYERS {len(qm.layers)}",
             f"static const float {name}_input_scale = {qm.input_scale:.9g}f;",
             f"static const int32_t {name}_input_zp = {qm.input_zp};", ""]
    for i, L in enumerate(qm.layers):
        n_in, n_out = L["Wq"].shape
        w = L["Wq"].T.ravel()
        lines.append(f"#define {name.upper()}_L{i}_IN {n_in}")
        lines.append(f"#define {name.upper()}_L{i}_OUT {n_out}")
        lines.append(f"static const int8_t {name}_l{i}_w[{w.size}] = {{" + ",".join(map(str, w)) + "};")
        lines.append(f"static const int32_t {name}_l{i}_b[{n_out}] = {{" + ",".join(map(str, L['bq'])) + "};")
        lines.append(f"static const int32_t {name}_l{i}_zin = {L['z_in']};")
        if L["last"]:
            sc = L["s_in"] * L["s_w"]
            lines.append(f"static const float {name}_l{i}_out_scale[{n_out}] = {{" +
                         ",".join(f"{v:.9g}f" for v in sc) + "};")
        else:
            lines.append(f"static const int32_t {name}_l{i}_m0[{n_out}] = {{" + ",".join(map(str, L['m0'])) + "};")
            lines.append(f"static const int32_t {name}_l{i}_rshift[{n_out}] = {{" + ",".join(map(str, L['rshift'])) + "};")
            lines.append(f"static const int32_t {name}_l{i}_zout = {L['z_out']};")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path
