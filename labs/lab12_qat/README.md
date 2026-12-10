# Lab 12: Quantisation-aware training

**Block D, Model compression** · Laptop only · About 2.5 hours · Feeds Assignment 3

## Aim

Train with the rounding in place (quantisation-aware training, QAT) and show it recovers the accuracy that post-training quantisation (PTQ) loses at very low bit widths.

**Hand in:** the PTQ vs QAT table, the figure, your answer on why QAT works, and the exit ticket.

## Theory

PTQ rounds the weights after training, so the model never had a chance to adapt. QAT keeps a float copy of every weight and, in each training step:

1. **forward**: quantises the weights (fake quantisation: quantise, then dequantise straight away), so the loss sees the rounding error;
2. **backward**: rounding has zero gradient almost everywhere, so it is treated as if it were the identity. This is the **straight-through estimator (STE)**: the gradient for the quantised weight is applied to the float weight;
3. **update**: the float weights move a little; some cross a rounding boundary and change level.

After training only the quantised weights are kept.

| | PTQ | QAT |
| --- | --- | --- |
| Needs training data and time | No (a little calibration data) | Yes |
| 8 bits | Usually enough | Rarely needed |
| 4 bits and below | Often loses accuracy | Recovers most of it |

**Worked example.** At 2 bits with a symmetric scale, each weight is −s, 0 or +s (ternary). A weight of 0.4s rounds to 0 and its contribution disappears. In QAT, if that hurts the loss, the gradient pushes the float weight up until it crosses 0.5s and becomes +s.

## Procedure

1. Run `python labs/lab12_qat/lab12.py`.
2. Read `qat()` and find where the fake quantisation goes in. Then read `edgelab/nn.py`: where does the STE happen? (Hint: `effective_weight` and `backward`.)
3. Fill in the table. Open `results/qat_recovery.png`: how many epochs does QAT need?
4. Change `EPOCHS` to 5 and to 50. When does more QAT stop helping?
5. Extension: add 8-bit fake quantisation of the hidden activations too (`m.act_fn`). Does accuracy change?

## Results

| Weights | PTQ accuracy | QAT accuracy (integer model) |
| --- | --- | --- |
| 3-bit per-tensor | | |
| 2-bit per-tensor | | |
| 2-bit per-channel | | |

**What you should see:** 2-bit per-tensor PTQ collapses to about 0.3, and QAT brings it back to within a point or two of float. QAT moves only about 3% of the weights to a new level.

## Viva questions

1. Why can't the true gradient of rounding be used?
2. What does the model keep in float during QAT, and what is thrown away after?
3. Why start QAT from a trained float model instead of from random weights?
4. Your 8-bit PTQ model already matches float. Would you still do QAT? Why or why not?

## Exit ticket

The project's word model loses 3 points at 4 bits with PTQ. Write the three steps you would take with QAT and what you would measure.
