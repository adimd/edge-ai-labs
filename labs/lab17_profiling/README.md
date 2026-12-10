# Lab 17: Profiling on the board

**Block E, Deployment and measurement** · ESP32-S3 board · About 3 hours · Feeds Assignment 4 and the project cost breakdown

## Aim

Put the int8 word model on the ESP32-S3, check it gives the same answers as Python, and measure how its speed depends on where the weights live and which kernel runs it. Turn the time into energy and battery life.

**Hand in:** the benchmark table, the accuracy check, the energy table with your datasheet source, and the exit ticket.

## Theory

**Placement.** Weights can stay in **flash** (read through a cache), be copied to **PSRAM** (large, slower, also cached) or to **internal SRAM** (small, fastest). The first inference after a reset is often slower: the cache is cold.

**Kernels.** The same maths can be coded in different ways:

- the **plain** kernel computes Σ (x − z_in) × w directly;
- the **unrolled** kernel takes the zero point out (Σ x·w − z_in Σ w) and handles four products per loop.

ESP-NN, Espressif's optimised library, goes further with the ESP32-S3's SIMD instructions (16 int8 multiply-adds at once). The project kit's `KERNEL` and `BENCH` commands (Assignment 4) switch it on and off.

**Measuring fairly.** Warm up, repeat many times, report the **median** (not the mean, which one interrupt can spoil) and keep the first run separately.

**Energy.** Energy per inference = time × active power. From the datasheet take the active power at your clock speed; multiply by inferences per day; add sleep power for the rest of the day; divide the battery's energy (mAh × V × 3.6 J) by the daily total.

**Worked example.** At 100 mW (example value only: use your datasheet), 800 µs per inference costs 80 µJ. One inference every 20 ms all day is 4.32 million inferences, 4.32 × 10^6 × 80 µJ = 346 J a day for the model alone. A 2,000 mAh, 3.7 V battery holds 2 × 3.7 × 3,600 = 26,640 J, so about 77 days, before counting MFCC, the radio and the time the CPU is awake between inferences. That is why the doorbell wakes the word model only after a wave or knock.

## Procedure

1. Make the model header (do this first):

   ```
   python labs/lab17_profiling/lab17.py --prepare --native
   ```

   `--native` compiles the board's C code on your laptop and checks it matches Python on every test clip.
2. Open `bench_placement/bench_placement.ino` and upload it (same Tools settings as Lab 2, PSRAM **OPI PSRAM**).
3. Run the benchmark and the on-board accuracy check:

   ```
   python labs/lab17_profiling/lab17.py --port <PORT>
   ```

4. Find the active and deep-sleep power in the ESP32-S3 datasheet. Then:

   ```
   python labs/lab17_profiling/lab17.py --port <PORT> --power-mw <P> --sleep-mw <S> --per-day 200000
   ```

5. Put the smaller model from Lab 15 on the board (`--prepare --hidden 20,16`), upload again and repeat. How much faster is it?
6. Use the project kit's `KERNEL ... simd` and `BENCH` to compare with ESP-NN.

## Results

| Weights in | Kernel | First run (µs) | Median (µs) | Fastest (µs) |
| --- | --- | --- | --- | --- |
| flash | plain | | | |
| flash | unrolled | | | |
| PSRAM | plain | | | |
| PSRAM | unrolled | | | |
| SRAM | plain | | | |
| SRAM | unrolled | | | |
| ESP-NN (project kit) | SIMD | | | |

| Check | Value |
| --- | --- |
| Same answer as Python (board) | / |
| Board accuracy | |
| Active power and source (table, page) | |
| Energy per inference (µJ) | |
| Days on one battery | |

## Viva questions

1. Why is the first run slower than the median?
2. Why can flash be nearly as fast as SRAM for this model, but not for a 2 MB one?
3. Why does taking the zero point out of the loop make the kernel faster?
4. Your energy number covers only the model. List three other things on the doorbell that use energy.

## Exit ticket

Using your table, where would you put each of the doorbell's two models, and with which kernel? Give the time and energy per inference for your choice.

> The C code (`dense_int8.h`, `model_runner.h`) is checked on a laptop: it gives the same class as Python on every test clip with both kernels. The sketch has not yet been run on a physical board.
