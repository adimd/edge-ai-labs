"""A small fully connected network (MLP) in NumPy, with training by hand-written backprop.

Written so every step is visible. It supports the extras the labs need:
- masks:      pruned weights stay at zero (Lab 13)
- weight_fn:  weights pass through a function in the forward pass, such as fake
              quantisation; the backward pass treats it as identity, which is the
              straight-through estimator (Lab 12)
- act_fn:     the same for hidden activations
- teacher:    knowledge distillation from a teacher's logits (Lab 14)
"""
from __future__ import annotations

import copy

import numpy as np


def softmax(z, T: float = 1.0):
    z = z / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y, n):
    out = np.zeros((len(y), n), np.float32)
    out[np.arange(len(y)), y] = 1
    return out


class MLP:
    """Dense layers with ReLU between them; the last layer gives logits."""

    def __init__(self, sizes, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.W = [(rng.normal(0, np.sqrt(2.0 / m), (m, n))).astype(np.float32)
                  for m, n in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(n, np.float32) for n in sizes[1:]]
        self.masks = [None] * len(self.W)
        self.weight_fn = None
        self.act_fn = None

    # ---------------------------------------------------------------- forward
    def effective_weight(self, i):
        w = self.W[i] if self.masks[i] is None else self.W[i] * self.masks[i]
        return self.weight_fn(w) if self.weight_fn is not None else w

    def forward(self, X, keep: bool = False):
        a = X
        cache = []
        L = len(self.W)
        for i in range(L):
            w = self.effective_weight(i)
            z = a @ w + self.b[i]
            cache.append((a, w, z))
            if i < L - 1:
                a = np.maximum(z, 0)
                if self.act_fn is not None:
                    a = self.act_fn(a)
            else:
                a = z
        return (a, cache) if keep else a

    def predict(self, X):
        return self.forward(X).argmax(1)

    def accuracy(self, X, y):
        return float((self.predict(X) == y).mean())

    # ---------------------------------------------------------------- backward
    def backward(self, dlogits, cache):
        grads_W, grads_b = [], []
        dz = dlogits
        for i in reversed(range(len(self.W))):
            a_in, w, _ = cache[i]
            grads_W.insert(0, a_in.T @ dz)
            grads_b.insert(0, dz.sum(0))
            if i > 0:
                da = dz @ w.T
                dz = da * (cache[i - 1][2] > 0)       # ReLU gradient
        return grads_W, grads_b

    # ---------------------------------------------------------------- size
    def n_params(self):
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    def n_nonzero(self):
        return int(sum(np.count_nonzero(self.effective_weight(i)) + self.b[i].size
                       for i in range(len(self.W))))

    def macs(self):
        """Multiply-accumulates per input (one per weight in a dense layer)."""
        return int(sum(w.size for w in self.W))

    def copy(self):
        return copy.deepcopy(self)


def train(model: MLP, X, y, epochs: int = 30, lr: float = 3e-3, batch: int = 64,
          seed: int = 0, teacher_logits=None, T: float = 4.0, alpha: float = 0.5,
          weight_decay: float = 0.0, verbose: bool = False, X_val=None, y_val=None):
    """Train with Adam on cross-entropy (or the distillation loss if teacher_logits is given).

    Distillation loss = alpha * CE(true labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T)
    Returns a list of (epoch, train loss, validation accuracy) tuples.
    """
    rng = np.random.default_rng(seed)
    n_cls = model.sizes[-1]
    Y = one_hot(y, n_cls)
    mW = [np.zeros_like(w) for w in model.W]
    vW = [np.zeros_like(w) for w in model.W]
    mb = [np.zeros_like(b) for b in model.b]
    vb = [np.zeros_like(b) for b in model.b]
    b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
    history = []
    for ep in range(epochs):
        idx = rng.permutation(len(X))
        total = 0.0
        for s in range(0, len(X), batch):
            j = idx[s:s + batch]
            logits, cache = model.forward(X[j], keep=True)
            p = softmax(logits)
            n = len(j)
            ce = -np.mean(np.sum(Y[j] * np.log(p + 1e-12), axis=1))
            if teacher_logits is None:
                loss = ce
                d = (p - Y[j]) / n
            else:
                q_T = softmax(teacher_logits[j], T)
                p_T = softmax(logits, T)
                kl = np.mean(np.sum(q_T * (np.log(q_T + 1e-12) - np.log(p_T + 1e-12)), axis=1))
                loss = alpha * ce + (1 - alpha) * T * T * kl
                d = (alpha * (p - Y[j]) + (1 - alpha) * T * (p_T - q_T)) / n
            total += loss * n
            gW, gb = model.backward(d, cache)
            step += 1
            for i in range(len(model.W)):
                g = gW[i] + weight_decay * model.W[i]
                mW[i] = b1 * mW[i] + (1 - b1) * g
                vW[i] = b2 * vW[i] + (1 - b2) * g * g
                model.W[i] -= lr * (mW[i] / (1 - b1 ** step)) / (np.sqrt(vW[i] / (1 - b2 ** step)) + eps)
                mb[i] = b1 * mb[i] + (1 - b1) * gb[i]
                vb[i] = b2 * vb[i] + (1 - b2) * gb[i] * gb[i]
                model.b[i] -= lr * (mb[i] / (1 - b1 ** step)) / (np.sqrt(vb[i] / (1 - b2 ** step)) + eps)
                if model.masks[i] is not None:
                    model.W[i] *= model.masks[i]
        val = model.accuracy(X_val, y_val) if X_val is not None else float("nan")
        history.append((ep + 1, total / len(X), val))
        if verbose:
            print(f"  epoch {ep + 1:3d}  loss {total / len(X):.4f}  val acc {val:.3f}")
    return history
