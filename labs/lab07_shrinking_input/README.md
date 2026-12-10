# Lab 7: Shrinking the input

**Block B, Sensor data and features** · Laptop only · About 2 hours · Leads into Lab 8

## Aim

Find out how small the input to the word and gesture models can get before accuracy falls, and how much compute and memory that saves.

**Hand in:** both results tables, the figure, your best setting, and the exit ticket.

## Theory

The input size multiplies the cost of every layer after it. For a dense first layer, MACs = inputs × neurons. Three ways to shrink MFCC input:

- **fewer mel bands** (40 → 20): cheaper filterbank, same number of inputs if you keep 13 coefficients;
- **fewer coefficients** (13 → 8): fewer inputs;
- **a larger hop** (20 ms → 40 ms): fewer frames, fewer inputs, and fewer FFTs per second.

For motion, a **lower sample rate** means fewer values to stream and store, but fast events (a knock lasts about 40 ms) can fall between samples. The Nyquist rule says you must sample at more than twice the highest frequency you need.

**Worked example.** Reference: 49 frames × 13 = 637 inputs, first layer 637 × 64 = 40,768 MACs. With hop 640 and 8 coefficients: 25 × 8 = 200 inputs, 200 × 64 = 12,800 MACs, under a third, and 25 FFTs a second instead of 49.

## Procedure

1. Run `python labs/lab07_shrinking_input/lab07.py`. The words are noisy (SNR −3 dB, like a busy street).
2. Add two settings of your own to `SETTINGS`. Try to find the smallest input that stays within 2 points of the reference.
3. Change `snr_db` to 10 (quiet) and −6 (very noisy). Does the smallest safe input change?
4. Look at the gesture table. At which sample rate do knocks start to be missed? Why?
5. Work out how many FFTs per second each setting needs (one per frame) and add it to the table.

## Results

| Setting | Frames | Inputs | Model MACs | FFTs per second | Test accuracy |
| --- | --- | --- | --- | --- | --- |
| reference | 49 | 637 | | 49 | |
| your setting 1 | | | | | |
| your setting 2 | | | | | |

| Gesture sample rate (Hz) | Bytes per window | Test accuracy |
| --- | --- | --- |
| 50 | | |
| 25 | | |
| 10 | | |
| 5 | | |

**What you should see:** the word model keeps most of its accuracy down to about 200 inputs, a third of the cost. Gestures hold at 25 Hz and drop at 10 Hz. With 90 test clips, one clip is about 1 point of accuracy, so differences of 1 to 2 points are noise: run twice with different seeds before you trust them.

## Viva questions

1. Why does using 20 mel bands instead of 40 not change the number of model inputs?
2. What does a larger hop lose, in terms of speech?
3. A knock lasts 40 ms. What is the lowest sample rate that is sure to catch it?
4. Why is shrinking the input often cheaper than any compression method in Block D?

## Exit ticket

Pick one input setting for the doorbell's word model. Give its input size, MACs and accuracy, and one risk.
