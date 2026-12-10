# Lab plan

Twenty labs, one a week, 2 to 3 hours each. Every lab uses the same small datasets so results can be compared across labs, and each feeds an assignment or the doorbell project.

```
A. Foundations (1-4) -> B. Data and features (5-7) -> C. Efficient design (8-9)
-> D. Compression (10-15) -> E. Deployment (16-17) -> F. After deployment and responsible AI (18-20)
```

## Block A: Foundations

| Lab | What students do | What they learn | Runs on | Feeds |
| --- | --- | --- | --- | --- |
| 1 Edge or cloud? | Same model on the laptop and behind a FastAPI server; time each call, count bytes | BLERP in numbers | Laptop | Assignment 1 |
| 2 Meet the board | Toolchain, serial, chip and memory info, integer vs float timing, SRAM vs PSRAM vs flash reads | The memory map of a microcontroller | Board | All board labs |
| 3 How numbers are stored | Bits of float32, float16, bfloat16, Q format, int8; overflow of int16 sums | Why int8 weights need int32 sums | Laptop | Labs 10 to 12 |
| 4 Is a neural net needed? | Rule, k-NN, decision tree and MLP on the same gestures | When a classical model is enough | Laptop | Lab 8 |

## Block B: Sensor data and features

| Lab | What students do | What they learn | Runs on | Feeds |
| --- | --- | --- | --- | --- |
| 5 Streaming sensor data | Packets with sequence numbers and checksums, ring buffer, sliding windows; lose packets on purpose | Real-time data with little RAM | Board (or simulate) | Assignment 2 |
| 6 Building MFCC | Every MFCC stage in NumPy; the same in C on the board; compare | Feature extraction, board vs Python checks | Board | Assignment 2 |
| 7 Shrinking the input | Mel bands, coefficients, hop; gesture sample rate | Input size multiplies every layer's cost | Laptop | Lab 8 |

## Block C: Efficient model design

| Lab | What students do | What they learn | Runs on | Feeds |
| --- | --- | --- | --- | --- |
| 8 Counting the cost | Weights, MACs, activations; standard vs depthwise separable | Where cost comes from | Laptop | Labs 13, 17 |
| 9 Folding and factorising | Fold batch norm and standardisation; SVD low-rank layers | Operator fusion; when low rank pays | Laptop | Lab 15 |

## Block D: Model compression

| Lab | What students do | What they learn | Runs on | Feeds |
| --- | --- | --- | --- | --- |
| 10 Your own quantiser | Scale, zero point, error bound; per-tensor vs per-channel; bits and SQNR; clipping | How quantisation works inside | Laptop | Assignment 3 |
| 11 Post-training quantisation | Calibration, integer-only inference with fixed-point rescaling, bit sweep, C export | PTQ end to end | Laptop | Assignment 3, Lab 17 |
| 12 Quantisation-aware training | Fake quantisation with the straight-through estimator at 2 and 3 bits | Why QAT recovers accuracy | Laptop | Assignment 3 |
| 13 Pruning | One-shot vs iterative magnitude pruning; CSR storage; structured neuron pruning | What pruning really saves on an MCU | Laptop | Lab 15 |
| 14 Knowledge distillation | Soft targets and temperature; teacher labels a transfer set | When distillation helps | Laptop | Lab 15 |
| 15 Putting it together | Weight clustering; distil, prune, quantise in order | The order of methods and their costs | Laptop | Project |

## Block E: Deployment and measurement

| Lab | What students do | What they learn | Runs on | Feeds |
| --- | --- | --- | --- | --- |
| 16 Converting with LiteRT | float32, dynamic-range and full-integer conversion; read scales and zero points | The production toolchain | Laptop or Colab | Lab 17 |
| 17 Profiling on the board | Weights in flash, PSRAM, SRAM; plain vs unrolled kernel; fair timing; energy and battery | Where a model should live | Board | Assignment 4, project |

## Block F: After deployment and responsible AI

| Lab | What students do | What they learn | Runs on | Feeds |
| --- | --- | --- | --- | --- |
| 18 Learning on the device | Nearest centroid vs last-layer retraining for a new gesture; memory budget | Personalisation without full training | Board | Project |
| 19 Federated learning and drift | FedAvg over 10 simulated devices, IID vs non-IID; input and confidence drift alarms | Learning without sharing data; noticing change | Laptop | Lab 20 |
| 20 Responsible edge AI | Per-group accuracy before and after compression and in noise; a fix; privacy audit; model card | Fairness and privacy by design | Laptop | Project report |

## Extension labs

- **Model updates over the air:** version a model, roll it out to a few simulated devices, check, roll back on failure.
- **Small language models at the edge:** run a 0.5B model through Ollama at Q4 and Q8; compare speed, memory and answers.
- **Benchmarking like MLPerf Tiny:** a fair, repeatable timing harness and a one-page results report.

## Suggested assessment

Each lab out of 10: results tables 5, viva 3, exit ticket 2. The best 15 of 20 count.
