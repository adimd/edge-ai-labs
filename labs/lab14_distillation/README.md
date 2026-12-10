# Lab 14: Knowledge distillation

**Block D, Model compression** · Laptop only · About 2.5 hours · Leads into Lab 15

## Aim

Train a tiny student network (2.4% of the teacher's size) from a large teacher. See what the teacher's soft probabilities carry, and measure when distillation actually helps.

**Hand in:** the soft-target table, the figure, the student table, your explanation of the results, and the exit ticket.

## Theory

A **teacher** is a large, accurate model. A **student** is the small model that must run on the device. Instead of learning only from one-hot labels, the student learns from the teacher's output probabilities, softened with a **temperature** T:

```
p_i(T) = exp(z_i / T) / Σ_j exp(z_j / T)
loss = α × CE(true label, student) + (1 − α) × T² × KL(teacher_T ‖ student_T)
```

- At T = 1 a confident teacher gives almost one-hot outputs.
- At larger T the small probabilities grow, showing which wrong classes are *close* (a 3 looks a bit like a 9 and a 5). This is the "dark knowledge".
- T² keeps the soft part's gradient the same size as T changes.

A teacher can also label **new, unlabelled data** (a transfer set). On the edge this is often the biggest gain: recordings are cheap, labels are not.

**Worked example (from the notes).** Teacher logits (3, 1, 0). At T = 1: e³, e¹, e⁰ = 20.1, 2.72, 1, so p = (0.84, 0.11, 0.04). At T = 4: e^0.75, e^0.25, e^0 = 2.12, 1.28, 1, so p = (0.48, 0.29, 0.23). The ranking stays, the gaps shrink.

## Procedure

1. Check the worked example by hand, then run `python labs/lab14_distillation/lab14.py`.
2. Section 2: open `results/soft_targets.png`. Which digits does the teacher think this 3 resembles?
3. Section 3: fill in the table. Which change helped the student most: soft targets, or the teacher labelling new images?
4. Change `N_LABELLED` to 20 and to 200. How does the gap between "alone" and "with the teacher" change?
5. Change `alpha` in the soft-target runs to 0.5 and 0.8. Does any setting beat hard teacher labels? Explain what you find: a negative result is still a result.

## Results

| Student | Mean accuracy | Spread |
| --- | --- | --- |
| Alone, 60 labelled | | |
| Alone, 600 labelled | | |
| Same data as teacher, soft T=4 | | |
| 60 labelled + teacher labels new images (hard) | | |
| 60 labelled + teacher, soft T=4 | | |

**What you should see:** the student alone on 60 labels gets about 0.81. With the teacher labelling 569 new images it reaches about 0.96, as good as having 600 human labels. On this easy task soft targets give no further gain; they help more when many classes are similar and the student is not too small.

## Viva questions

1. Why does the soft part of the loss get multiplied by T²?
2. Why do soft targets at T = 1 carry almost nothing extra here?
3. Why might a student trained by a teacher beat one trained on the same labels alone? Why did it not here?
4. What are the risks of letting a teacher label data with nobody checking?

## Exit ticket

You have 200 labelled doorbell recordings and 5,000 unlabelled ones. Describe how you would train the board's word model, and what you would measure to know it worked.
