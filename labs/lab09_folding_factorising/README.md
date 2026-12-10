# Lab 9: Folding and factorising

**Block C, Efficient model design** · Laptop only · About 2 hours · Leads into Lab 15

## Aim

Remove work from a model without changing what it computes (folding), and remove weights at a small cost in accuracy (low-rank factorisation).

**Hand in:** the folding differences, the rank table, the figure, and the exit ticket.

## Theory

**Operator fusion (folding).** Batch normalisation after a layer computes γ (z − μ) / √(σ² + ε) + β. At inference μ, σ², γ, β are constants, so with k = γ / √(σ² + ε):

```
W_folded = W × k          (each output column scaled)
b_folded = (b − μ) × k + β
```

One layer now does the work of two. The same trick folds input standardisation (x − mean) / std into the first layer, so the board never computes it.

**Low-rank factorisation.** A dense layer W (m × n) is replaced by A (m × r) followed by B (r × n), with no activation between. The SVD gives the best A and B for each rank r. Weights fall from m × n to r (m + n), which only helps when r < mn / (m + n).

**Worked example.** For the first layer of the word model, m = 637, n = 64: break-even r = 40,768 / 701 ≈ 58. At r = 16: 16 × 701 = 11,216 weights, 28% of the original.

## Procedure

1. Run `python labs/lab09_folding_factorising/lab09.py`.
2. Section 1: by hand, fold γ = 2, β = 1, μ = 0.5, σ² = 0.25 (ε = 0) into a layer with w = 3, b = 0.1. Check with a one-line NumPy calculation.
3. Section 2: confirm the folded model gives the same accuracy on raw MFCC. Why does this matter on the board?
4. Section 3: find the smallest rank that keeps accuracy within 2 points of the original. How many weights does it save?
5. Extension: fine-tuning after factorising usually recovers accuracy. Plan how you would do it with `edgelab.nn` (hint: the two thin layers need no ReLU between them).

## Results

| Check | Largest difference |
| --- | --- |
| Batch norm folded | |
| Standardisation folded | |

| Rank r | Weights | vs original | Test accuracy |
| --- | --- | --- | --- |
| 64 | | | |
| 32 | | | |
| 16 | | | |
| 8 | | | |

**What you should see:** folding changes results by less than 10^−4 (rounding only). Accuracy holds to about r = 32, falls at r = 16 and collapses below 8. The singular values fall slowly, so this layer is not very low-rank.

## Viva questions

1. Why can batch norm be folded at inference but not during training?
2. Why must there be no ReLU between A and B?
3. What do the singular values tell you about how compressible a layer is?
4. Which saves more for the word model: rank 32, or shrinking the input to 200 (Lab 7)?

## Exit ticket

Name one change from this lab that is free (no accuracy cost) and one that is not. Give the number that shows it.
