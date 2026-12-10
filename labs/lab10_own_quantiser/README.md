# Lab 10: Your own quantiser

**Block D, Model compression** · Laptop only · About 2.5 hours · Feeds Assignment 3

## Aim

Write int8 quantisation from scratch, prove the error is bounded, and find out why per-channel scales and careful ranges matter.

**Hand in:** the five results tables, the figure, your hand calculations, and the exit ticket.

## Theory

Quantisation maps a real value r to an integer q with a **scale** S and a **zero point** Z:

```
q = clip(round(r / S) + Z, qmin, qmax)        r ≈ S × (q − Z)
```

| | Symmetric | Asymmetric |
| --- | --- | --- |
| Range | [−max\|r\|, +max\|r\|] | [min r, max r], widened to include 0 |
| S | max\|r\| / 127 | (max − min) / 255 |
| Z | 0 | qmin − round(min / S) |
| Used for | Weights | Activations (after ReLU they are all ≥ 0) |

Rounding moves a value by at most half a step, so **the error is at most S / 2** inside the range. Values outside the range are **clipped**.

**Per-tensor vs per-channel.** One scale for a whole weight matrix is set by its largest value. If one output channel has large weights, every other channel gets a coarse step. One scale per output channel fixes this at the cost of storing a few more numbers.

**Bits.** Each bit halves the step. Signal-to-quantisation-noise ratio grows by about 6 dB per bit.

**Worked example (from the notes).** Weights (−0.62, 0.15, 0.40, −0.05, 0.31): S = 0.62 / 127 = 0.004882. 0.15 / S = 30.7, round to 31, recovered 0.1513, error 0.0013 ≤ S/2 = 0.00244.

## Procedure

1. Work out the worked example by hand for all five weights. Then run `python labs/lab10_own_quantiser/lab10.py` and check.
2. Section 2: by hand, quantise an activation of 3.0 with S = 6 / 255, Z = −128.
3. Section 3: open the figure. Explain why channel 3 is fine in both cases but the others are not.
4. Section 4: does the SQNR grow by about 6 dB per bit? At which bit width does it fall apart?
5. Section 5: which range would you choose, and what would you check before trusting it?
6. Extension: write `quantize_per_channel(W, bits)` yourself without looking at `edgelab/quant.py`, and test it against `quant.fake_quant_symmetric`.

## Results

| Weight | int8 | Recovered | Error |
| --- | --- | --- | --- |
| −0.62 | | | |
| 0.15 | | | |
| 0.40 | | | |
| −0.05 | | | |
| 0.31 | | | |

| | Per-tensor | Per-channel |
| --- | --- | --- |
| Average relative error | | |
| Levels used by a normal channel | | |

| Bits | SQNR (dB) |
| --- | --- |
| 8 | |
| 6 | |
| 4 | |
| 2 | |

**What you should see:** the largest error equals S / 2 exactly. Per-channel error is about 15 times lower than per-tensor with the outlier channel. SQNR is about 39 dB at 8 bits and near 0 dB at 2 bits.

## Viva questions

1. Why must real 0 be exactly representable?
2. Why are weights quantised symmetrically and activations asymmetrically?
3. What extra numbers must the board store for per-channel quantisation?
4. When would clipping the range hurt accuracy?

## Exit ticket

The doorbell's first layer has 64 output channels. Per-channel scales cost how many extra bytes (float32 each)? Is it worth it?
