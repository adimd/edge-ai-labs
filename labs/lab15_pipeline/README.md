# Lab 15: Putting it together

**Block D, Model compression** · Laptop only · About 2.5 hours · Feeds the project

## Aim

Add one more method (weight clustering), then chain distillation, structured pruning and quantisation into one pipeline, measuring size, MACs and accuracy after every step.

**Hand in:** the clustering table, the pipeline table, the figure, your own pipeline variant, and the exit ticket.

## Theory

**Weight clustering** (weight sharing) replaces every weight in a layer with the nearest of k shared values (found with k-means). Each weight is stored as a log2(k)-bit index into a small table (the codebook). It saves storage, not computation: the board looks the value up and multiplies as usual.

**Order matters.** A typical order, from the course notes:

1. pick an efficient architecture and input size (Labs 7 and 8);
2. distil into a small student if a good teacher exists (Lab 14);
3. prune structurally and fine-tune (Lab 13);
4. quantise last: int8 PTQ, or QAT for fewer bits (Labs 11 and 12);
5. measure accuracy, and on the device, after **every** step.

Quantising last means each earlier step works with full-precision weights, and the quantiser sees the final weights.

| Method | Reduces | Needs retraining | MCU speed-up |
| --- | --- | --- | --- |
| int8 quantisation | Size × 4, energy | PTQ no, QAT yes | Yes |
| Structured pruning | Size, MACs | Fine-tuning | Yes |
| Unstructured pruning | Size (sparse storage) | Fine-tuning | Usually no |
| Distillation | Size, MACs | Yes | Yes |
| Low-rank factorisation | Size, MACs | Fine-tuning | Yes, if rank is small |
| Weight clustering | Storage | Fine-tuning helps | No |

**Worked example (from the notes).** A float32 model with 2 million parameters is 8 MB. Distilled to a quarter: 500,000 parameters, 2 MB. Quantised to int8: 500 KB, 16 times smaller than where it started.

## Procedure

1. Run `python labs/lab15_pipeline/lab15.py`.
2. Section 1: check the byte count for k = 16 by hand (indices plus three codebooks).
3. Section 2: fill in the pipeline table. Which step saved the most bytes? The most MACs? Which cost the most accuracy?
4. Make your own variant: change the student size, how many neurons are kept, or the bit width. Aim for the smallest model within 2 points of the teacher.
5. Try the steps in a different order (quantise, then prune). What goes wrong?

## Results

| Stage | Weights | MACs | Bytes | Accuracy |
| --- | --- | --- | --- | --- |
| Teacher (float32) | | | | |
| Distilled student | | | | |
| + structured pruning | | | | |
| + int8 PTQ | | | | |
| or 4-bit QAT | | | | |
| Your variant | | | | |

**What you should see:** the final int8 model is about 58 times smaller than the teacher with about 15 times fewer MACs, at the same accuracy on this test set (120 clips, so one clip is 0.8 points). Clustering to 8 values (3 bits) keeps accuracy; 2 values does not.

## Viva questions

1. Why is quantisation done last?
2. Clustering and quantisation both store a few bits per weight. What is the difference on the board?
3. Which step would you skip if you had no time for retraining?
4. Why must accuracy be measured on the device and not only on the laptop?

## Exit ticket

Pick two optimisation methods for your project's models and say what each one costs you, with a number from this lab for each.
