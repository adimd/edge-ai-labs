"""Feature extraction: MFCC for sound, simple statistics for motion.

The MFCC here is written step by step so students can print every stage (Lab 6).
Default settings give 49 frames x 13 coefficients = 637 numbers per one-second clip,
the same input size as the course's word model.
"""
from __future__ import annotations

import numpy as np

from .data import SR


def frame_signal(x, frame_len: int = 640, hop: int = 320):
    """Cut a signal into overlapping frames, shape (n_frames, frame_len)."""
    n = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def hamming(n: int):
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))


def power_spectrum(frames, n_fft: int = 1024):
    """|FFT|^2 / n_fft of each (windowed) frame, keeping n_fft/2 + 1 bins."""
    spec = np.fft.rfft(frames, n=n_fft)
    return (np.abs(spec) ** 2) / n_fft


def hz_to_mel(f):
    return 2595.0 * np.log10(1 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1)


def mel_filterbank(n_mels: int = 40, n_fft: int = 1024, sr: int = SR,
                   fmin: float = 20.0, fmax: float | None = None):
    """Triangular filters equally spaced on the mel scale, shape (n_mels, n_fft/2 + 1)."""
    fmax = fmax or sr / 2
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        lo, c, hi = bins[m - 1], bins[m], bins[m + 1]
        for k in range(lo, c):
            fb[m - 1, k] = (k - lo) / max(c - lo, 1)
        for k in range(c, hi):
            fb[m - 1, k] = (hi - k) / max(hi - c, 1)
    return fb


def dct_matrix(n_in: int, n_out: int):
    """Orthonormal DCT-II matrix, shape (n_out, n_in)."""
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    m = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in)) * np.sqrt(2.0 / n_in)
    m[0] /= np.sqrt(2.0)
    return m


def mfcc(x, frame_len: int = 640, hop: int = 320, n_fft: int = 1024,
         n_mels: int = 40, n_mfcc: int = 13, sr: int = SR, return_stages: bool = False):
    """MFCC of a 1-D signal, shape (n_frames, n_mfcc)."""
    frames = frame_signal(np.asarray(x, dtype=np.float64), frame_len, hop)
    windowed = frames * hamming(frame_len)
    pspec = power_spectrum(windowed, n_fft)
    mel = pspec @ mel_filterbank(n_mels, n_fft, sr).T
    logmel = np.log(mel + 1e-6)
    coeffs = logmel @ dct_matrix(n_mels, n_mfcc).T
    if return_stages:
        return coeffs, dict(frames=frames, windowed=windowed, power=pspec, mel=mel, logmel=logmel)
    return coeffs


def mfcc_batch(audio, **kw):
    """MFCC of many clips, flattened to one vector per clip."""
    return np.stack([mfcc(a, **kw).ravel() for a in audio]).astype(np.float32)


def standardise(train, *others):
    """Scale features to zero mean and unit variance using the training set only."""
    mu = train.mean(0)
    sd = train.std(0) + 1e-6
    return [(a - mu) / sd for a in (train, *others)]


def imu_features(window):
    """30 statistics of one IMU window (T, 6): mean, std, min, max, energy per axis."""
    w = np.asarray(window)
    d = w - w.mean(0)
    return np.concatenate([w.mean(0), w.std(0), w.min(0), w.max(0), (d ** 2).mean(0)])


def imu_feature_batch(windows):
    return np.stack([imu_features(w) for w in windows]).astype(np.float32)
