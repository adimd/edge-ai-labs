# Lab 13: Pruning

**Block D, Model compression** · Laptop only · About 2.5 hours · Leads into Lab 15

## Aim

Remove the weights and neurons that matter least, compare one-shot with iterative pruning, and find out what pruning really saves on a microcontroller.

**Hand in:** the tables from sections 2, 3 and 5, the figure, the storage table, and the exit ticket.

## Theory

**Magnitude pruning** sets the weights with the smallest |w| to zero, on the idea that they contribute least. **Sparsity** is the share of weights that are zero.

- **One-shot**: prune to the target sparsity in one go.
- **Iterative**: prune a little (say 25% of what is left), fine-tune so the rest can compensate, repeat. After n rounds the sparsity is 1 − 0.75^n.

**Unstructured vs structured.**

| | Unstructured (single weights) | Structured (whole neurons or channels) |
| --- | --- | --- |
| Accuracy at a given size | Better | Worse at first, recovers with fine-tuning |
| Storage | Needs indexes (sparse format) to save anything | The matrices are simply smaller |
| Speed on an MCU | Usually none: dense kernels multiply the zeros | Real: fewer MACs |

In compressed sparse row (CSR) format each kept int8 weight also needs a 2-byte index, so storage only wins when more than about two thirds of the weights are zero.

**Worked example (from the notes).** How many rounds of removing 25% of the remaining weights reach 85% sparsity? 1 − 0.75^n ≥ 0.85 → 0.75^n ≤ 0.15 → n ≥ 6.6, so 7 rounds (86.7%).

## Procedure

1. Run `python labs/lab13_pruning/lab13.py`.
2. Compare one-shot and iterative pruning at 95% sparsity. Open `results/pruning.png`.
3. Section 4: check the CSR byte count for 90% sparsity by hand.
4. Section 5: which number of neurons would you keep? Does fine-tuning matter more for structured or unstructured pruning?
5. Change `magnitude_masks` to prune each layer separately (a threshold per layer) instead of one global threshold. Which layer gets pruned most with the global threshold, and why?

## Results

| Sparsity | One-shot accuracy | Iterative accuracy |
| --- | --- | --- |
| 0.5 | | |
| 0.8 | | |
| 0.9 | | |
| 0.95 | | |

| Neurons kept (layer 0) | MACs | Accuracy, fine-tuned |
| --- | --- | --- |
| 64 | | |
| 32 | | |
| 16 | | |

**What you should see:** iterative pruning keeps accuracy to about 94% sparsity; one-shot falls from about 90%. Structured pruning to 32 neurons halves the MACs at no cost after fine-tuning. The unstructured model is no faster with a dense kernel.

## Viva questions

1. Why does iterative pruning beat one-shot at high sparsity?
2. Why does a 50%-sparse model take more storage in CSR than dense?
3. Why does structured pruning give a speed-up on an MCU but unstructured does not?
4. What does it mean that pruning 90% of weights barely changed accuracy?

## Exit ticket

You need the word model to run in half the time on the ESP32-S3. Which kind of pruning would you use, and how much? Give the numbers.
