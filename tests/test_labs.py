"""Smoke tests: every lab script runs from start to end (in fast mode), and the board's C code
gives the same results as Python when compiled on the laptop."""
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LABS = sorted((ROOT / "labs").glob("lab*/lab*.py"))
ENV = dict(os.environ, EDGELAB_FAST="1", MPLBACKEND="Agg", NETWORK_DELAY_MS="5")
HAS_GCC = shutil.which("gcc") is not None


def has_tensorflow():
    try:
        import tensorflow  # noqa: F401
        return True
    except ImportError:
        return False


def run(script, *args, timeout=600):
    r = subprocess.run([sys.executable, str(script), *args], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, f"{script.name} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def test_twenty_labs_exist():
    assert len(LABS) == 20


@pytest.mark.parametrize("script", LABS, ids=[p.parent.name for p in LABS])
def test_lab_runs(script):
    if script.parent.name.startswith("lab16") and not has_tensorflow():
        pytest.skip("Lab 16 needs TensorFlow (requirements-litert.txt)")
    if script.parent.name.startswith("lab02"):
        out = run(script, "--list")            # no board in CI: just list the ports
        assert "Serial ports found" in out
        return
    if script.parent.name.startswith("lab17"):
        run(script, "--prepare", "--native", "--no-sketch")   # keep the committed model_data.h
        return
    run(script)


@pytest.mark.skipif(not HAS_GCC, reason="needs gcc")
def test_stream_receiver_c_matches_python(tmp_path):
    stream = tmp_path / "stream.bin"
    out = run(ROOT / "labs/lab05_streaming/lab05.py", "--seconds", "5", "--drop", "0.03",
              "--corrupt", "0.03", "--export-bytes", str(stream))
    py = out.strip().splitlines()[-1].split(":")[1].split()
    exe = tmp_path / "stream_native"
    subprocess.run(["gcc", "-O2", "-I", str(ROOT / "labs/lab05_streaming/stream_receiver"),
                    str(ROOT / "tests/native/stream_native.c"), "-lm", "-o", str(exe)], check=True)
    c = subprocess.run([str(exe), str(stream)], capture_output=True, text=True, check=True).stdout.split()
    assert c == py


@pytest.mark.skipif(not HAS_GCC, reason="needs gcc")
def test_mfcc_c_matches_python():
    out = run(ROOT / "labs/lab06_mfcc/lab06.py", "--native")
    row = [ln for ln in out.splitlines() if "C on laptop" in ln][0].split()
    assert float(row[3]) < 1e-3


@pytest.mark.skipif(not HAS_GCC, reason="needs gcc")
def test_integer_model_c_matches_python():
    out = run(ROOT / "labs/lab17_profiling/lab17.py", "--prepare", "--native", "--no-sketch")
    rows = [ln.split() for ln in out.splitlines() if "kernel" in ln and ln.strip()[0] in "pu"]
    assert rows and all(float(r[2]) == 1.0 for r in rows)


@pytest.mark.skipif(not HAS_GCC, reason="needs gcc")
def test_centroid_c_matches_python():
    out = run(ROOT / "labs/lab18_on_device_learning/lab18.py", "--native")
    assert "same answer as Python on 100.0%" in out
