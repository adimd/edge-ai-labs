"""Counting what a layer costs: weights, multiply-accumulates (MACs) and activation memory."""
from __future__ import annotations


def dense(n_in: int, n_out: int, bias: bool = True):
    w = n_in * n_out + (n_out if bias else 0)
    return dict(kind="dense", weights=w, macs=n_in * n_out, out_values=n_out)


def conv2d(h_out: int, w_out: int, c_in: int, c_out: int, k: int = 3, bias: bool = True):
    """Standard convolution: every output channel looks at every input channel."""
    w = k * k * c_in * c_out + (c_out if bias else 0)
    return dict(kind=f"conv {k}x{k}", weights=w, macs=k * k * c_in * c_out * h_out * w_out,
                out_values=h_out * w_out * c_out)


def depthwise(h_out: int, w_out: int, c: int, k: int = 3, bias: bool = True):
    """Depthwise convolution: one k x k filter per channel, channels never mix."""
    w = k * k * c + (c if bias else 0)
    return dict(kind=f"depthwise {k}x{k}", weights=w, macs=k * k * c * h_out * w_out,
                out_values=h_out * w_out * c)


def pointwise(h_out: int, w_out: int, c_in: int, c_out: int, bias: bool = True):
    """1x1 convolution: mixes channels at each position."""
    return conv2d(h_out, w_out, c_in, c_out, k=1, bias=bias) | {"kind": "pointwise 1x1"}


def depthwise_separable(h_out: int, w_out: int, c_in: int, c_out: int, k: int = 3):
    return [depthwise(h_out, w_out, c_in, k), pointwise(h_out, w_out, c_in, c_out)]


def summary(layers, bytes_per_weight: float = 4, bytes_per_act: float = 4):
    """Totals for a list of layers; peak activation memory = largest input + output pair."""
    tw = sum(L["weights"] for L in layers)
    tm = sum(L["macs"] for L in layers)
    peak = max(L["out_values"] for L in layers) * bytes_per_act
    return dict(weights=tw, macs=tm, weight_bytes=tw * bytes_per_weight, largest_activation_bytes=peak)
