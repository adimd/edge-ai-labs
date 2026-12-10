# Lab 4: Is a neural network needed?

**Block A, Foundations** · Laptop only · About 2 hours · Leads into Lab 8

## Aim

Solve one gesture task with a hand-written rule, k-nearest neighbours (k-NN), a decision tree and a small neural network (MLP), and decide which you would put on a microcontroller.

**Hand in:** the comparison table at three noise levels, your improved rule, and the exit ticket.

## Theory

Not every edge problem needs deep learning. A good rule of thumb:

1. If an expert can write the logic down, start with a **rule** (zero training, a few bytes).
2. If good features are known and data is small, try a **classical model**: a decision tree is a list of if-then tests; k-NN compares the input with stored examples.
3. Otherwise, or when the input is raw (audio, images), use a **neural network**.

| Model | What is stored | Cost per decision |
| --- | --- | --- |
| Rule | A few thresholds | A few comparisons |
| Decision tree | One feature number and threshold per node | One comparison per level |
| k-NN | Every training example | A distance to every example |
| MLP | All weights | One multiply-add per weight |

**Worked example.** k-NN with 450 examples of 30 float32 features stores 450 × 30 × 4 = 54,000 bytes and computes 450 distances per decision. A 30-32-6 MLP stores (30 × 32 + 32 + 32 × 6 + 6) × 4 = 4,760 bytes and does 1,152 multiply-adds.

## Procedure

1. Run `python labs/lab04_classical_vs_nn/lab04.py` and fill in the table for noise 0.25.
2. Change `NOISE` at the top to 0.05, then 0.5, and fill in the table again.
3. Read the printed tree. Which features does it test first? Do they match the physics of each gesture?
4. Improve the hand-written rule in `rule()` using what the tree told you. Aim to beat 0.82 at noise 0.25.
5. Estimate the bytes of each model on an ESP32-S3 if the features and MLP weights were int8.

## Results

| Noise | Rule | k-NN | Tree | MLP |
| --- | --- | --- | --- | --- |
| 0.05 | | | | |
| 0.25 | | | | |
| 0.5 | | | | |

| Model | Bytes | ms per window (laptop) |
| --- | --- | --- |
| Rule | | |
| k-NN | | |
| Tree | | |
| MLP | | |

**What you should see:** at noise 0.25, the tree and the MLP both near 0.99 to 1.00, k-NN close behind, the rule around 0.8. The tree is about 100 bytes; k-NN is the largest by far.

## Viva questions

1. Why does k-NN get larger as you collect more data, while the tree and MLP do not?
2. The tree splits on `mean_gx` first. What does that feature mean physically?
3. When would you still choose the MLP over the tree?
4. Why do k-NN and the MLP need standardised features, but the tree does not?

## Exit ticket

For the doorbell's gestures, would you ship the tree or the MLP? Give two numbers from your table that support your choice.
