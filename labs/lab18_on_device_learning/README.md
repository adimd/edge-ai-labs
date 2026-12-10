# Lab 18: Learning on the device

**Block F, After deployment** · Laptop, then ESP32-S3 board · About 2.5 hours · Feeds the project

## Aim

Let a user teach the doorbell a new gesture with a handful of examples, on the device. Compare nearest-centroid learning with last-layer retraining, and count the memory each needs.

**Hand in:** the few-shot table, the figure, the memory table, the board check, and the exit ticket.

## Theory

Training a whole network on a microcontroller is hard: it needs every layer's activations, gradients and optimiser state, plus labelled data and energy. Two cheap alternatives keep the trained model **frozen** as a feature extractor (here: input → 32 hidden values) and learn only at the end:

| Method | Learns | Gradients | Memory |
| --- | --- | --- | --- |
| Nearest centroid | The mean feature vector of each class | None | Classes × features |
| Last-layer retraining | A new final layer | Only for that layer | Weights × 3 (weights, gradients, momentum) + stored examples |

**Nearest centroid**: keep a running sum and count per class; predict the class whose mean is closest. Adding a class is one addition per feature.

**Forgetting.** If the last layer is retrained only on the new gesture, it forgets the old ones. Keeping a few stored examples of each old class prevents this, at a memory cost.

**Worked example (from the notes).** Gesture A: (3, 1), (4, 2), (5, 3); gesture B: (8, 7), (9, 8), (10, 6). Centroids: A = (4, 2), B = (9, 7). For (6, 4): distance² to A = 4 + 4 = 8, to B = 9 + 9 = 18, so it is A.

## Procedure

1. Run `python labs/lab18_on_device_learning/lab18.py --native`. The factory model knows five gestures; "circle" is new.
2. Section 2: with how many examples does each method reach 90% on "circle"? Which keeps the old gestures better?
3. Section 3: check the memory numbers by hand for nearest centroid and last-layer retraining.
4. In `last_layer`, change the stored examples per old class from 5 to 0 and to 20. What happens to the old gestures?
5. Upload `centroid_learner/centroid_learner.ino` and run `python labs/lab18_on_device_learning/lab18.py --port <PORT>`. The board learns from the examples and predicts the test set; compare with Python.

## Results

| Examples of "circle" | Centroid: all 6 | Centroid: circle | Last layer: all 6 | Last layer: circle |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 5 | | | | |
| 20 | | | | |

| Method | Bytes on the device |
| --- | --- |
| Nearest centroid | |
| Last layer | |
| Whole network | |

| Check | Value |
| --- | --- |
| C on laptop: same answer as Python | |
| Board: same answer as Python | |

**What you should see:** nearest centroid reaches about 0.92 on all six gestures with five examples, in under 1 KB. Last-layer retraining learns "circle" better with many examples but loses some old gestures with only five stored per class.

## Viva questions

1. Why does nearest centroid need no gradients?
2. Why does last-layer retraining need three copies of the weights?
3. What is catastrophic forgetting, and how do stored examples help?
4. A user teaches the doorbell with three noisy examples. Which method is safer, and why?

## Exit ticket

Your board has 8 KB free for learning. Which method fits, and how many new gestures could a user add?

> `centroid.h` is checked on a laptop: same answer as Python on every test window. The sketch has not yet been run on a physical board.
