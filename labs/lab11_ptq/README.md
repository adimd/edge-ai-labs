# Lab 11: Post-training quantisation

**Block D, Model compression** · Laptop only · About 2.5 hours · Feeds Assignment 3 and Lab 17

## Aim

Quantise a trained word model to int8 without retraining, run it with integers only, find how few bits the weights can have, and export it for the board.

**Hand in:** the tables from sections 4 to 6, the figure, the step-by-step numbers from section 3, and the exit ticket.

## Theory

**Post-training quantisation (PTQ)** takes a trained float model and:

1. quantises each weight matrix (symmetric, one scale per output channel);
2. runs a few hundred **calibration** examples through the float model to record the range of every activation, and picks a scale and zero point for each;
3. quantises each bias to int32 with scale s_in × s_w.

At run time each layer is integers only:

```
acc  = Σ (q_in − z_in) × q_w + q_bias                 int32
q_out = round(acc × M) + z_out,  M = s_in × s_w / s_out
```

M is a real number below 1. The board has no float here, so M is written as **m0 / 2^shift** with m0 a 31-bit integer: one integer multiply and one shift. A ReLU is just a clip at z_out.

**Worked example.** If s_in = 0.05, s_w = 0.002 and s_out = 0.1, then M = 0.001 = 0.512 × 2^−9, so m0 = round(0.512 × 2^31) = 1,099,511,628 and shift = 31 + 9 = 40. An accumulator of 50,000 becomes round(50,000 × 0.001) = 50.

## Procedure

1. Run `python labs/lab11_ptq/lab11.py`.
2. Section 3: check the printed rescale by hand: compute M from the scales, then m0 / 2^shift. Do they agree to 8 digits?
3. Section 4: how often do the int8 and float models give the same answer?
4. Section 5: at what bit width does per-tensor fail? Per-channel? Open `results/ptq_bits.png`.
5. Section 6: why does one calibration example give a larger logit error?
6. Open `results/word_model_int8.h`. Find the weights of layer 0, the multipliers, and the zero points. You will put this file on the board in Lab 17.

## Results

| | Float32 | int8 PTQ |
| --- | --- | --- |
| Test accuracy | | |
| Size (bytes) | | |
| Same answer as float | – | |

| Weight bits | Accuracy, per-channel | Accuracy, per-tensor | Bytes |
| --- | --- | --- | --- |
| 8 | | | |
| 4 | | | |
| 3 | | | |
| 2 | | | |

| Calibration examples | Mean logit error |
| --- | --- |
| 1 | |
| 20 | |
| 100 | |

**What you should see:** int8 matches float on every test clip at a quarter of the size. Per-channel weights hold down to 3 bits; per-tensor starts to slip at 3 and collapses at 2. About 20 calibration examples are enough here.

## Viva questions

1. Why is the bias stored in int32 and not int8?
2. Why must the rescale use m0 and a shift on a microcontroller?
3. How is ReLU done in the integer model?
4. What happens if the calibration data does not look like real data (for example, all silence)?

## Exit ticket

Your model must fit in 25 KB. Which bit width and scale type would you choose, and what accuracy do you lose?
