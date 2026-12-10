# Lab 20: Responsible edge AI

**Block F, Responsible AI** · Laptop only · About 2.5 hours · Feeds the project report (evaluation and responsible AI)

## Aim

Check whether the word model serves all its users equally, whether compression and noise widen the gap, fix it and measure the fix, audit what data leaves the device, and write a model card.

**Hand in:** the four tables, your edited `results/model_card.md`, and the exit ticket.

## Theory

**One accuracy number can hide unfairness.** If 90% of the training voices are lower, the model may learn them well and higher voices (often women and children) less well. Always report accuracy **per group**, on a test set with enough examples of each group.

**Compression is not neutral.** Quantisation and pruning remove the model's "spare" capacity. The examples that were hardest, often from the smallest groups, are the first to suffer. Re-check per-group accuracy after every compression step, not just overall accuracy.

**Fixes** start with the data: collect more examples from the under-served group (here we rebalance), then re-measure. Reweighting the loss and per-group thresholds are other options.

**Privacy by design.** The best way to protect data is not to collect or send it. India's Digital Personal Data Protection Act, 2023 expects consent for a specified purpose and processing of only the personal data that purpose needs. An edge design that sends only decisions follows this by construction.

**A model card** is a one-page summary of what a model does, what it was trained and tested on, how well it does for each group, and its known limits.

**Worked example.** Raw audio at 16 kHz, int16, all day: 16,000 × 2 × 86,400 = 2.76 GB. MFCC features (637 float32 per second): 220 MB. The doorbell's decisions: about 2 KB, over a million times less than raw audio.

## Procedure

1. Run `python labs/lab20_responsible_ai/lab20.py`.
2. Section 2: which group loses more at 2 bits and after pruning? Why might that be?
3. Section 3: at which noise level does the gap grow the most?
4. Section 4: the fix balances the training data. Try a cheaper fix that keeps the original data: repeat each higher-voice clip 5 times in training (oversampling). How much of the gap does it close?
5. Section 5: for each row of the privacy table, say who could misuse the data and how.
6. Edit `results/model_card.md` with your own numbers and at least two limits you found in this course.

## Results

| Model | Lower voices | Higher voices | Gap |
| --- | --- | --- | --- |
| float32 | | | |
| int8 PTQ | | | |
| int2 PTQ | | | |
| 95% pruned | | | |
| Balanced data, int8 | | | |
| Your oversampling fix, int8 | | | |

| SNR (dB) | Lower voices | Higher voices | Gap |
| --- | --- | --- | --- |
| 20 | | | |
| 0 | | | |
| −10 | | | |

**What you should see:** with 10% higher voices the gap is about 10 points. It grows to 15 to 17 points at 2 bits, after heavy pruning, and in heavy noise. Balanced training data closes it.

## Viva questions

1. Why must the test set be balanced even if the training set is not?
2. Why can compression hurt a small group more than a large one?
3. Is sending MFCC features instead of audio enough to protect privacy? Why or why not?
4. What would you put under "known limits" for the doorbell?

## Exit ticket

Write the two sentences about fairness and privacy that you will put in your project report, each with a number from this lab.
