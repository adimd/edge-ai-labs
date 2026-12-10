# Lab 6: Building MFCC step by step

**Block B, Sensor data and features** · Laptop, then ESP32-S3 board · About 2.5 hours · Feeds Assignment 2

## Aim

Build MFCC features one stage at a time, see what each stage does to a spoken word, then run the same code on the board and show it gives the same numbers as Python.

**Hand in:** the stage figure, the comparison table, the board timing, and the exit ticket.

## Theory

MFCC (mel-frequency cepstral coefficients) turn one second of sound into a small grid of numbers that describes the *shape* of the spectrum over time.

| Stage | One second at 16 kHz becomes | Why |
| --- | --- | --- |
| 1. Frames of 640 samples, hop 320 | 49 × 640 | Speech changes; treat 40 ms at a time |
| 2. Hamming window | 49 × 640 | Avoid clicks at the frame edges smearing the spectrum |
| 3. FFT 1024, power | 49 × 513 | Energy at each frequency (15.6 Hz apart) |
| 4. 40 mel filters | 49 × 40 | Group frequencies the way the ear hears them |
| 5. Log | 49 × 40 | We hear loudness on a log scale |
| 6. DCT, keep 13 | 49 × 13 = 637 | Keep the smooth envelope, drop fine detail |

The mel scale: mel = 2595 × log10(1 + f / 700). Filters are narrow at low frequencies and wide at high ones.

**Worked example.** With a 1,024-point FFT at 16 kHz, bin k is at k × 16000 / 1024 = 15.6k Hz. A formant at 1,400 Hz is near bin 90. The 640-sample frame is zero-padded to 1,024 before the FFT.

## Procedure

1. Run `python labs/lab06_mfcc/lab06.py` and open `results/mfcc_stages_urgent.png`. Find the three syllables in each panel.
2. Run it for two other words (`--word yes`, `--word message`). How do their pictures differ?
3. Read `mfcc_on_board/mfcc.h`. Match each function to a stage in the table.
4. If you have gcc, run the board's C code on your laptop and compare:

   ```
   python labs/lab06_mfcc/lab06.py --native
   ```

5. Upload `mfcc_on_board/mfcc_on_board.ino` and run on the board:

   ```
   python labs/lab06_mfcc/lab06.py --port <PORT>
   ```

6. Change one thing on both sides, for example 20 mel bands instead of 40 in `mfcc.h` (`MF_NMELS`) and in the Python call. Do they still match? How long does the board take now?

## Results

| Compared with Python | Largest difference | Mean difference | Time for one second (ms) |
| --- | --- | --- | --- |
| C on laptop | | | – |
| ESP32-S3, 40 mel bands | | | |
| ESP32-S3, 20 mel bands | | | |

**What you should see:** the C code matches Python to about 10^−4 (float32 versus float64 rounding). One second of MFCC takes some tens of milliseconds on the board, far less than one second, so it keeps up with live audio.

## Viva questions

1. Why is a window applied before the FFT?
2. Why are mel filters wider at high frequencies?
3. Why take the log before the DCT, and not after?
4. The board's result differs slightly from Python. Where does the difference come from, and is it a problem?

## Exit ticket

If MFCC takes 30 ms per second of audio, what fraction of the CPU does the doorbell's ears use? What is left for the models?

> `mfcc.h` is tested on a laptop against Python (largest difference about 5 × 10^−5). The sketch has not yet been run on a physical board.
