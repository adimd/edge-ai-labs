# Lab 2: Meet the board

**Block A, Foundations** · ESP32-S3 board · About 2 hours · Needed for every board lab

## Aim

Set up the toolchain, talk to the ESP32-S3 over USB, and measure its three kinds of memory and how fast it does integer and float arithmetic.

**Hand in:** your `results/board_report.txt`, the memory table, and the exit-ticket answer.

## Theory

A microcontroller has small, fast memory and larger, slower memory:

| Memory | Size on a typical ESP32-S3 board | Speed | Holds |
| --- | --- | --- | --- |
| Internal SRAM | about 512 KB, part used by the system | Fastest | Working data, the tensor arena |
| PSRAM (external RAM) | 2 to 8 MB | Slower, has a cache | Large buffers, big models |
| Flash | 4 to 16 MB | Slowest for random reads, cached | Program and constant data (model weights) |

Where a model's weights and activations live decides how fast it runs. Lab 17 comes back to this with a real model.

**Worked example.** A model with 45,000 int8 weights needs 45 KB. It fits in SRAM, but a model with 2 million int8 weights (2 MB) does not, so it must go to PSRAM or stay in flash.

## Procedure

1. Install Arduino IDE 2.x and the board package **esp32 by Espressif Systems**, version 3.x (Boards Manager).
2. Tools menu: Board **ESP32S3 Dev Module**, USB CDC On Boot **Enabled**, PSRAM **OPI PSRAM**.
3. Open `meet_the_board/meet_the_board.ino` and upload it. Open the Serial Monitor at 115200 baud, type `INFO` and press Enter. Close the Serial Monitor: only one program can use the port.
4. From the repo root, find your port and run the script:

   ```
   python labs/lab02_meet_the_board/lab02.py --list
   python labs/lab02_meet_the_board/lab02.py --port <PORT>
   ```

5. Change Tools > CPU Frequency to 80 MHz, upload again and repeat `MATH`. Then set it back to 240 MHz.

## Results

| Quantity | Value |
| --- | --- |
| Chip, cores, clock | |
| Flash size (bytes) | |
| Internal heap size and free (bytes) | |
| PSRAM size and free (bytes) | |
| int32 multiply-add (ns), 240 MHz | |
| float multiply-add (ns), 240 MHz | |
| int32 multiply-add (ns), 80 MHz | |
| Read 10 × 64 KB from SRAM / PSRAM / flash (µs) | |

## Viva questions

1. Why does the board reset when Python opens the port?
2. Why is `volatile` used in the timing loops? What would the compiler do without it?
3. Reading from PSRAM and flash went through a cache. Would a bigger buffer change the result? Why?
4. Did the timing scale with the clock frequency? What does that tell you about where the time goes?

## Exit ticket

Your word model needs 45 KB of weights and 20 KB of activations. Using your numbers, where would you put each, and why?

> The sketch has been checked for correctness but not yet run on a physical board. If something does not compile on your version of the board package, note the error: that is part of the lab.
