# %% [markdown]
# # Lab 2: Meet the board
# Talks to meet_the_board.ino and saves what the board says.
# Usage:  python labs/lab02_meet_the_board/lab02.py --port COM5      (or /dev/ttyACM0)
#         python labs/lab02_meet_the_board/lab02.py --list           (show ports)

# %% Setup
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import board, utils  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--port")
p.add_argument("--list", action="store_true")
args, _ = p.parse_known_args()

if args.list or not args.port:
    print("Serial ports found:", board.list_ports() or "none")
    if not args.port:
        print("Run again with --port <PORT>.")
        sys.exit(0)

# %% Ask the board
OUT = utils.results_dir(__file__)
s = board.open_port(args.port)
report = []
for cmd in ["INFO", "MATH", "MEM"]:
    utils.header(cmd)
    lines = board.command(s, cmd)
    for line in lines:
        print(" ", line)
    report += [f"## {cmd}"] + lines + [""]
s.close()
(OUT / "board_report.txt").write_text("\n".join(report))
print(f"\nSaved {OUT / 'board_report.txt'}")
