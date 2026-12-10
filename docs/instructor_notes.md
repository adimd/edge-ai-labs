# Instructor notes

## Before the semester

1. Flash one ESP32-S3 with each of the five sketches and run its lab once with `--port`. They are compiled in CI but **not yet run on a physical board**:
   - `labs/lab02_meet_the_board/meet_the_board`
   - `labs/lab05_streaming/stream_receiver` (921,600 baud requested; USB CDC ignores the baud rate)
   - `labs/lab06_mfcc/mfcc_on_board`
   - `labs/lab17_profiling/bench_placement` (needs `model_data.h`; a default one is committed)
   - `labs/lab18_on_device_learning/centroid_learner`
2. Check the lab PCs: Python 3.10+, `pip install -r requirements.txt`, gcc if you want students to run the `--native` checks (MinGW on Windows).
3. Lab 16 needs TensorFlow; Google Colab is the easy route on weak PCs.

## Expected results (reference runs, normal mode)

Numbers vary a little by platform and seed; the shape of each result should hold.

| Lab | Headline result |
| --- | --- |
| 1 | Device about 0.05 ms per decision; cloud about the network delay plus a few ms. JSON window 12.9 KB vs 1 byte for the decision |
| 3 | int16 sum of 64 products wraps to a wrong value; int32 is exact |
| 4 | Noise 0.25: rule 0.82, k-NN 0.99, tree 0.99 (110 bytes), MLP 1.00 |
| 5 | Clean stream: 0 lost, 499 windows in 10 s; C receiver = Python receiver |
| 6 | Board C MFCC within 5 × 10^−5 of Python |
| 7 | Accuracy holds down to about 200 inputs (a third of the MACs) |
| 8 | Word model 43,110 weights; separable CNN about 83% fewer MACs |
| 9 | Folding changes nothing (10^−5); rank 32 keeps accuracy, rank 8 does not |
| 10 | Per-channel error about 15 times lower than per-tensor with an outlier channel; SQNR about 6 dB per bit |
| 11 | int8 = float on every test clip; per-channel holds to 3 bits, per-tensor collapses at 2 |
| 12 | 2-bit per-tensor: PTQ about 0.31, QAT about 0.98 |
| 13 | Iterative pruning holds to about 94% sparsity; structured pruning to 32 neurons halves MACs at no cost |
| 14 | Student alone on 60 labels about 0.81; with the teacher labelling 569 new images about 0.96. Soft targets add nothing on this easy task (a deliberate discussion point) |
| 15 | Final int8 model about 58 times smaller than the teacher, same accuracy |
| 16 | float 174 KB, int8 about 47 KB; LiteRT weight scales equal edgelab's exactly |
| 17 | C integer model = Python on every test clip (both kernels) |
| 18 | Nearest centroid with 5 examples about 0.92 on all six gestures in 792 bytes |
| 19 | FedAvg IID about 0.95 vs central 0.97; non-IID about 0.64. The confidence alarm fires twice before the drift (a deliberate discussion point) |
| 20 | Gap between voice groups about 10 points; 15 to 17 at 2 bits, after pruning, in heavy noise; balanced data closes it |

## Deliberate discussion points

- **Lab 14:** soft targets do not beat hard teacher labels here. Ask students why (an easy task, a confident teacher, a tiny student). A negative result reported honestly earns full marks.
- **Lab 19:** the confidence alarm uses the training set as its reference, which is over-confident. Students fix it with held-out data.
- **Lab 19:** FedAvg moves more bytes than the raw images; federated learning buys privacy, not bandwidth, in this case.
- **Lab 13:** a 98%-sparse model is no faster with a dense kernel.

## Timing

Each lab script runs in under a minute in normal mode on a laptop (Lab 16 about 10 s plus TensorFlow start-up). The whole test suite runs in about a minute.

## Datasets

- `edgelab.data.load_digits_split`: scikit-learn digits (8 × 8 images, 10 classes).
- `edgelab.data.make_word_dataset`: synthetic one-second words at 16 kHz for six doorbell commands, two voice groups, adjustable noise.
- `edgelab.data.make_gesture_dataset`: synthetic 2-second, 50 Hz, 6-axis IMU windows for six gestures.

All are generated in code from a seed, so every student gets the same data unless you change the seed (for example, per team).
