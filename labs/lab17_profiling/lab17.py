# %% [markdown]
# # Lab 17: Profiling on the board
#   python labs/lab17_profiling/lab17.py --prepare        make model_data.h for the sketch (always do this first)
#   python labs/lab17_profiling/lab17.py --native         run the board's C code on this laptop (needs gcc)
#   python labs/lab17_profiling/lab17.py --port <PORT>    benchmark on the board and check its accuracy
# Energy and battery (numbers from YOUR datasheet and battery):
#   ... --power-mw <active power> --sleep-mw <sleep power> --battery-mah 2000 --voltage 3.7 --per-day 4320000

# %% Setup
import argparse
import pathlib
import shutil
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import board, data, features as F, nn, quant, utils  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
SKETCH = HERE / "bench_placement"
OUT = utils.results_dir(__file__)
p = argparse.ArgumentParser()
p.add_argument("--prepare", action="store_true")
p.add_argument("--no-sketch", action="store_true", help="do not overwrite bench_placement/model_data.h")
p.add_argument("--native", action="store_true")
p.add_argument("--port")
p.add_argument("--hidden", default="64,32", help="hidden layer sizes, e.g. 20,16 for the Lab 15 model")
p.add_argument("--n", type=int, default=200, help="inferences per benchmark")
p.add_argument("--power-mw", type=float, help="active power from the datasheet (mW)")
p.add_argument("--sleep-mw", type=float, help="deep-sleep power from the datasheet (mW)")
p.add_argument("--battery-mah", type=float, default=2000)
p.add_argument("--voltage", type=float, default=3.7)
p.add_argument("--per-day", type=int, default=24 * 3600 * 50,
               help="inferences per day (default: one every 20 ms hop, all day)")
p.add_argument("--time-us", type=float, help="time per inference (us), if you measured it before")
args, _ = p.parse_known_args()
if not (args.prepare or args.native or args.port or args.power_mw):
    args.prepare = args.native = True

# %% 1. Make the model and its C header
if args.prepare or not (OUT / "model_data.h").exists():
    utils.header("1. Train, quantise (int8 PTQ) and export the word model")
    hidden = [int(h) for h in args.hidden.split(",")]
    audio, y, g = data.make_word_dataset(20 if utils.FAST else 80, seed=4, snr_db=0)
    X = F.mfcc_batch(audio)
    Xtr, ytr, Xte, yte = data.split(X, y)
    Xtr, Xte = F.standardise(Xtr, Xte)
    m = nn.MLP([637, *hidden, 6])
    if len(hidden) != 2:
        sys.exit("the sketch expects exactly two hidden layers")
    nn.train(m, Xtr, ytr, epochs=utils.epochs(40, 3))
    qm = quant.QuantizedMLP.from_float(m, Xtr[:100])
    quant.export_c_header(qm, OUT / "model_data.h", "word")
    if not args.no_sketch:
        shutil.copy(OUT / "model_data.h", SKETCH / "model_data.h")
        print(f"  wrote {SKETCH / 'model_data.h'} (upload the sketch again to use it)")
    q_in = qm.quantize_input(Xte).astype(np.int8)
    np.savez(OUT / "test_set.npz", q_in=q_in, y=yte, py_pred=qm.predict(Xte))
    print(f"  model 637-{hidden[0]}-{hidden[1]}-6: int8 accuracy {qm.accuracy(Xte, yte):.3f}, {qm.size_bytes():,} bytes")

ts = np.load(OUT / "test_set.npz")

# %% 2. The same C code on this laptop
if args.native:
    utils.header("2. The board's C code, compiled on this laptop")
    if shutil.which("gcc") is None:
        print("  gcc not found: skip this step, or install gcc (MinGW on Windows).")
    else:
        build = OUT / "native_build"                      # the sketch's headers + this model
        build.mkdir(exist_ok=True)
        for h in ["dense_int8.h", "model_runner.h"]:
            shutil.copy(SKETCH / h, build / h)
        shutil.copy(OUT / "model_data.h", build / "model_data.h")
        exe = OUT / "run_native"
        subprocess.run(["gcc", "-O2", "-I", str(build), str(HERE / "native" / "run_native.c"), "-o", str(exe)],
                       check=True)
        raw = OUT / "inputs.raw"
        ts["q_in"].tofile(raw)
        res = np.array(subprocess.run([str(exe), str(raw)], capture_output=True, text=True, check=True)
                       .stdout.split(), int).reshape(-1, 2)
        utils.table([["plain kernel", np.mean(res[:, 0] == ts["py_pred"]), np.mean(res[:, 0] == ts["y"])],
                     ["unrolled kernel", np.mean(res[:, 1] == ts["py_pred"]), np.mean(res[:, 1] == ts["y"])]],
                    ["C on laptop", "same answer as Python", "accuracy"])

# %% 3. On the board
measured = {}
if args.port:
    utils.header("3. On the board")
    s = board.open_port(args.port)
    for ln in board.command(s, "INFO"):
        print(" ", ln)
    rows = []
    for place in ["flash", "psram", "sram"]:
        for kernel in ["plain", "unrolled"]:
            out = board.command(s, f"BENCH {place} {kernel} {args.n}", timeout=120)
            if out and out[-1].startswith("BENCH"):
                f = out[-1].split()
                first, med, mn = int(f[4]), int(f[6]), int(f[8])
                measured[(place, kernel)] = med
                rows.append([place, kernel, first, med, mn])
            else:
                rows.append([place, kernel, "-", " ".join(out), "-"])
    utils.table(rows, ["weights in", "kernel", "first run (us)", "median (us)", "fastest (us)"])
    same = correct = 0
    for x, py, yt in zip(ts["q_in"], ts["py_pred"], ts["y"]):
        s.write(b"INFER\n" + x.tobytes())
        cls = int(board.command(s, "", timeout=10)[-1].split()[1])
        same += cls == py
        correct += cls == yt
    s.close()
    n = len(ts["y"])
    print(f"\n  board vs Python: same answer on {same}/{n}; board accuracy {correct / n:.3f}")

# %% 4. Energy and battery
utils.header("4. Energy per inference and battery life")
t_us = args.time_us or (min(measured.values()) if measured else None)
if not (args.power_mw and t_us):
    print("  Give --power-mw (active power from the ESP32-S3 datasheet) and a time per inference")
    print("  (--time-us, or run with --port to measure one). Optionally --sleep-mw, --battery-mah,")
    print("  --voltage and --per-day. Write down which datasheet table and page you used.")
else:
    e_uj = args.power_mw * t_us / 1000                      # mW x us = nJ; /1000 = uJ
    day_s = 24 * 3600
    active_s = args.per_day * t_us / 1e6
    e_day_j = args.power_mw / 1000 * active_s + (args.sleep_mw or 0) / 1000 * (day_s - active_s)
    battery_j = args.battery_mah / 1000 * args.voltage * 3600
    rows = [["time per inference (us)", t_us], ["energy per inference (uJ)", e_uj],
            ["inferences per day", args.per_day], ["active seconds per day", active_s],
            ["energy per day, inference + sleep (J)", e_day_j], ["battery energy (J)", battery_j],
            ["days on one battery (model only)", battery_j / e_day_j if e_day_j else float("inf")]]
    utils.table(rows, ["quantity", "value"])
    print("  This counts only the model and sleep. MFCC, radio and sensors add to it: list them too.")
