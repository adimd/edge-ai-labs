# Lab 5: Streaming sensor data

**Block B, Sensor data and features** · ESP32-S3 board (or `--simulate`) · About 2.5 hours · Feeds Assignment 2

## Aim

Stream audio from Python to the board in real time, keep the last second in a ring buffer, cut sliding windows, and prove that nothing was lost on the way.

**Hand in:** the results table, your answers on packet size, and the exit ticket.

## Theory

A microphone gives 16,000 samples a second for ever. The board cannot keep them all, so it keeps a **ring buffer**: a fixed array where the newest sample overwrites the oldest. Every **hop** (here 320 samples, 20 ms) it copies the newest **window** (640 samples, 40 ms) and works on it.

Data comes in **packets** with a header, a sequence number and a checksum:

```
A5 5A | seq (2 bytes) | n (2 bytes) | n samples, int16 | checksum (1 byte)
```

- The **sync bytes** A5 5A let the receiver find the start of a packet again after an error.
- A **gap in sequence numbers** means packets were lost.
- A **wrong checksum** means a packet was damaged.

**Worked example.** One second of 16 kHz int16 audio is 32,000 bytes. With 256-sample packets there are 62.5 packets a second, each 512 + 7 = 519 bytes, so 32,438 bytes a second: 1.4% overhead. With 32-sample packets the overhead is 7 / 64 ≈ 11%.

## Procedure

1. Without a board, run the Python copy of the receiver:

   ```
   python labs/lab05_streaming/lab05.py --simulate
   ```

2. Make the network bad on purpose and check the receiver notices:

   ```
   python labs/lab05_streaming/lab05.py --simulate --drop 0.02 --corrupt 0.02
   ```

3. Read `stream_receiver/stream_core.h`. Find the parser's states, the ring buffer and where windows are made. The board runs exactly this code.
4. Upload `stream_receiver/stream_receiver.ino` (same Tools settings as Lab 2) and stream for real:

   ```
   python labs/lab05_streaming/lab05.py --port <PORT> --seconds 20
   ```

5. Try `--packet 32` and `--packet 512`. Does the board keep up? Watch "dropped" and how late the stream finished.
6. While streaming, open a busy program on the laptop. Does anything get lost?

## Results

| Run | Packets sent | Received | Bad checksum | Dropped | Windows | Expected windows |
| --- | --- | --- | --- | --- | --- | --- |
| Simulate, clean | | | | | | |
| Simulate, 2% drop and 2% corrupt | | | | | | |
| Board, 256 samples per packet | | | | | | |
| Board, 32 samples per packet | | | | | | |
| Board, 512 samples per packet | | | | | | |

**What you should see:** with a clean stream every packet arrives and the windows match the expected number (499 for 10 s). With drops, the receiver counts the gaps exactly.

## Viva questions

1. Why is a ring buffer used instead of a growing list?
2. What happens to the windows when a packet is lost? Would the model notice?
3. Why is the sequence number only 2 bytes? When does it wrap around, and does the gap count still work?
4. What is the trade-off between small and large packets?

## Exit ticket

Your doorbell also streams motion at 50 Hz with 6 axes in int16. How many bytes a second is that, and what packet size would you choose for it?

> The C code in `stream_core.h` is tested on a laptop against the Python receiver (`tests/native`). The sketch has not yet been run on a physical board.
