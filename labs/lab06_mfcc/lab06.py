# %% [markdown]
# # Lab 6: Building MFCC step by step
#   python labs/lab06_mfcc/lab06.py                  (NumPy, every stage, plus figures)
#   python labs/lab06_mfcc/lab06.py --native         (also run the board's C code on this laptop, needs gcc)
#   python labs/lab06_mfcc/lab06.py --port <PORT>    (also run it on the board: mfcc_on_board.ino)

# %% Setup
import argparse
import pathlib
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import board, data, features as F, utils  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = utils.results_dir(__file__)
p = argparse.ArgumentParser()
p.add_argument("--port")
p.add_argument("--native", action="store_true")
p.add_argument("--word", default="urgent", choices=data.WORDS)
args, _ = p.parse_known_args()

# %% 1. One clip, as the board would receive it (int16)
rng = np.random.default_rng(3)
clip16 = np.clip(data.make_word(args.word, 0, rng, snr_db=20) * 32767, -32768, 32767).astype(np.int16)
x = clip16 / 32768.0
utils.header(f"1. One second of '{args.word}': {len(x)} samples")

# %% 2. Every stage of MFCC
coeffs, st = F.mfcc(x, return_stages=True)
rows = [
    ["frames (640 samples, hop 320)", st["frames"].shape, "cut the signal into 40 ms pieces"],
    ["Hamming window", st["windowed"].shape, "fade each frame in and out to avoid edge clicks"],
    ["power spectrum (FFT 1024)", st["power"].shape, "energy at 513 frequencies, 15.6 Hz apart"],
    ["mel filterbank (40 bands)", st["mel"].shape, "group frequencies the way the ear does"],
    ["log", st["logmel"].shape, "loudness is heard on a log scale"],
    ["DCT, keep 13", coeffs.shape, "decorrelate; keep the smooth shape of the spectrum"],
]
utils.header("2. Stages and their shapes")
utils.table(rows, ["stage", "shape", "why"])
print(f"  input size for the word model: {coeffs.size} numbers (49 x 13)")

fig, ax = plt.subplots(4, 1, figsize=(8, 9))
ax[0].plot(np.arange(len(x)) / 16000, x, lw=0.5)
ax[0].set(title="waveform", xlabel="seconds")
ax[1].imshow(np.log(st["power"].T + 1e-9), origin="lower", aspect="auto", cmap="magma")
ax[1].set(title="log power spectrum", ylabel="FFT bin", xlabel="frame")
ax[2].imshow(st["logmel"].T, origin="lower", aspect="auto", cmap="magma")
ax[2].set(title="log mel energies (40 bands)", ylabel="mel band", xlabel="frame")
ax[3].imshow(coeffs.T, origin="lower", aspect="auto", cmap="coolwarm")
ax[3].set(title="MFCC (13 coefficients)", ylabel="coefficient", xlabel="frame")
utils.save_fig(fig, OUT / f"mfcc_stages_{args.word}.png")

fig, ax = plt.subplots(figsize=(8, 3))
fb = F.mel_filterbank()
ax.plot(np.arange(fb.shape[1]) * 16000 / 1024, fb.T, lw=0.7)
ax.set(title="40 mel filters: narrow at low frequencies, wide at high", xlabel="Hz")
utils.save_fig(fig, OUT / "mel_filters.png")


# %% 3. Compare with the board's C code
def compare(name, other):
    other = np.asarray(other).reshape(coeffs.shape)
    diff = np.abs(other - coeffs)
    utils.table([[name, float(diff.max()), float(diff.mean())]], ["compared with Python", "largest difference", "mean difference"])
    return diff.max()


if args.native:
    utils.header("3a. The board's mfcc.h compiled on this laptop")
    if shutil.which("gcc") is None:
        print("  gcc not found: skip this step, or install gcc (MinGW on Windows).")
    else:
        exe = OUT / "mfcc_native"
        subprocess.run(["gcc", "-O2", "-I", str(HERE / "mfcc_on_board"), str(HERE / "native" / "mfcc_native.c"),
                        "-lm", "-o", str(exe)], check=True)
        raw = OUT / "clip.raw"
        clip16.astype("<i2").tofile(raw)
        txt = subprocess.run([str(exe), str(raw)], capture_output=True, text=True, check=True).stdout
        compare("C on laptop", np.array(txt.split(), float))

if args.port:
    utils.header("3b. On the board")
    s = board.open_port(args.port, baud=921600)
    s.write(b"CLIP\n")
    s.write(clip16.astype("<i2").tobytes())
    lines = board.command(s, "", timeout=20)
    s.close()
    t_us = [int(ln.split()[1]) for ln in lines if ln.startswith("TIME_US")]
    nums = [float(v) for ln in lines if not ln.startswith(("TIME_US", "ERROR")) for v in ln.split()]
    compare("ESP32-S3", nums)
    if t_us:
        print(f"  MFCC of one second took {t_us[0] / 1000:.1f} ms on the board")
