# %% [markdown]
# # Lab 5: Streaming sensor data
# Python plays the microphone: it streams 16 kHz audio to the board in packets, in real time.
#   python labs/lab05_streaming/lab05.py --simulate        (no board: a Python copy of the receiver)
#   python labs/lab05_streaming/lab05.py --port <PORT>      (the real board, stream_receiver.ino)
#   options: --seconds 20  --drop 0.01 (lose 1% of packets on purpose)  --packet 256

# %% Setup
import argparse
import pathlib
import struct
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import board, data, utils  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--port")
p.add_argument("--simulate", action="store_true")
p.add_argument("--seconds", type=float, default=4 if utils.FAST else 20)
p.add_argument("--packet", type=int, default=256, help="samples per packet")
p.add_argument("--drop", type=float, default=0.0, help="fraction of packets to drop on purpose")
p.add_argument("--corrupt", type=float, default=0.0, help="fraction of packets to corrupt on purpose")
p.add_argument("--export-bytes", help="write the byte stream to a file (used by the C test)")
args, _ = p.parse_known_args()
if not (args.port or args.simulate or args.export_bytes):
    args.simulate = True
    print("No --port given: running the Python receiver (--simulate).")

SR, WIN, HOP, LOUD = 16000, 640, 320, 0.05


# %% 1. A "day at the door": words with quiet gaps
def make_day(seconds, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while sum(len(c) for c in out) < seconds * SR:
        out.append(rng.normal(0, 0.003, int(rng.uniform(0.5, 1.5) * SR)))            # quiet
        out.append(data.make_word(rng.choice(data.WORDS), rng.integers(0, 2), rng, snr_db=30))
    x = np.concatenate(out)[: int(seconds * SR)]
    return np.clip(x * 32767, -32768, 32767).astype(np.int16)


def packets(audio, n, drop=0.0, corrupt=0.0, seed=1):
    """Yield the bytes of each packet; some are dropped or corrupted on purpose."""
    rng = np.random.default_rng(seed)
    for seq, start in enumerate(range(0, len(audio), n)):
        chunk = audio[start:start + n]
        body = chunk.astype("<i2").tobytes()
        pkt = bytearray(b"\xA5\x5A" + struct.pack("<HH", seq & 0xFFFF, len(chunk)) + body
                        + bytes([sum(body) & 0xFF]))
        if rng.random() < drop:
            continue
        if rng.random() < corrupt:
            pkt[10] ^= 0xFF
        yield bytes(pkt)


# %% 2. The receiver, in Python (the same logic as stream_core.h)
class Receiver:
    def __init__(self):
        self.ring = np.zeros(SR, np.int16)
        self.head = self.total = 0
        self.packets = self.bad = self.dropped = self.samples = 0
        self.last_seq = -1
        self.since = self.windows = self.loud = 0
        self.max_rms = 0.0
        self.state, self.buf = 0, bytearray()

    def feed(self, chunk):
        self.buf += chunk
        while True:
            i = self.buf.find(b"\xA5\x5A")
            if i < 0 or len(self.buf) < i + 6:
                return
            seq, n = struct.unpack("<HH", self.buf[i + 2:i + 6])
            end = i + 6 + 2 * n + 1
            if len(self.buf) < end:
                return
            body = bytes(self.buf[i + 6:end - 1])
            ok = (sum(body) & 0xFF) == self.buf[end - 1]
            del self.buf[:end]
            if not ok:
                self.bad += 1
                continue
            if self.last_seq >= 0:
                self.dropped += (seq - self.last_seq - 1) & 0xFFFF
            self.last_seq = seq
            self.packets += 1
            self.samples += n
            for v in np.frombuffer(body, "<i2"):
                self.ring[self.head] = v
                self.head = (self.head + 1) % SR
                self.total += 1
                self.since += 1
                if self.since >= HOP and self.total >= WIN:
                    self.since = 0
                    w = np.roll(self.ring, -self.head)[-WIN:].astype(np.float64)
                    r = np.sqrt(np.mean(w * w)) / 32768
                    self.windows += 1
                    self.loud += r > LOUD
                    self.max_rms = max(self.max_rms, r)

    def stat(self):
        return [self.packets, self.bad, self.dropped, self.samples, self.windows, self.loud,
                int(self.max_rms * 1000)]


# %% 3. Stream it
audio = make_day(args.seconds)
pkts = list(packets(audio, args.packet, args.drop, args.corrupt))
n_sent = len(pkts)
expected_windows = (len(audio) - WIN) // HOP + 1
utils.header(f"Streaming {args.seconds:.0f} s of audio: {n_sent} packets of {args.packet} samples")

if args.export_bytes:
    pathlib.Path(args.export_bytes).write_bytes(b"".join(pkts))
    r = Receiver()
    r.feed(b"".join(pkts))
    print("python receiver:", " ".join(map(str, r.stat())))
    sys.exit(0)

if args.simulate:
    r = Receiver()
    t0 = time.perf_counter()
    for pk in pkts:
        r.feed(pk)
    stat = r.stat()
    print(f"  processed in {time.perf_counter() - t0:.2f} s (real time would be {args.seconds:.0f} s)")
else:
    s = board.open_port(args.port, baud=921600)
    period = args.packet / SR
    t0 = time.perf_counter()
    for k, pk in enumerate(pkts):
        while time.perf_counter() < t0 + k * period:      # keep to real time
            pass
        s.write(pk)
    late = time.perf_counter() - t0 - args.seconds
    time.sleep(1.5)
    lines = [ln for ln in s.read_all().decode(errors="replace").splitlines() if ln.startswith("STAT")]
    s.close()
    stat = [int(v) for v in lines[-1].split()[1:]]
    print(f"  finished {late * 1000:.0f} ms behind real time")

# %% 4. Check
names = ["packets", "bad checksum", "dropped", "samples", "windows", "loud windows", "max RMS x1000"]
utils.table(list(zip(names, stat)), ["receiver count", "value"])
print(f"\n  packets made: {len(range(0, len(audio), args.packet))}, sent: {n_sent}")
print(f"  windows expected with nothing lost: {expected_windows}")
lost = stat[2]          # gaps in the sequence numbers (a corrupted packet also leaves a gap)
print("  OK: nothing lost" if lost == 0 else
      f"  {lost} packets missing ({stat[1]} of them arrived corrupted and were thrown away)")
