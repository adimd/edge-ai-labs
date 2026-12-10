# Lab 8: Counting the cost

**Block C, Efficient model design** · Laptop only · About 2 hours · Used again in Labs 13 and 17

## Aim

Count, by formula and by code, the weights, multiply-accumulates (MACs) and activation memory of a model, and show why depthwise separable convolutions are the building block of small vision and audio models.

**Hand in:** the three results tables, your hand calculations, and the exit ticket.

## Theory

| Layer | Weights | MACs |
| --- | --- | --- |
| Dense, n_in → n_out | n_in × n_out (+ n_out bias) | n_in × n_out |
| Conv k × k, c_in → c_out, output H × W | k² × c_in × c_out (+ c_out) | k² × c_in × c_out × H × W |
| Depthwise k × k, c channels | k² × c (+ c) | k² × c × H × W |
| Pointwise 1 × 1, c_in → c_out | c_in × c_out (+ c_out) | c_in × c_out × H × W |

A **depthwise separable** convolution replaces one standard convolution with a depthwise one (each channel filtered on its own) followed by a pointwise one (channels mixed). Its cost relative to standard is 1/c_out + 1/k². With k = 3 and c_out = 64 that is 0.016 + 0.111 ≈ 0.13: about 8 times cheaper. MobileNet is built from these blocks.

**Activation memory** is what must be held while the model runs: at least the input and output of the largest layer. On a microcontroller this often matters more than the weights, because activations must be in fast RAM.

**Worked example.** A 3 × 3 convolution with 16 input and 48 output channels and a 24 × 24 output: weights = 9 × 16 × 48 = 6,912; MACs = 6,912 × 576 = 3,981,312. With 32 output channels both scale by 32 / 48.

## Procedure

1. Before running anything, work out by hand the weights and MACs of the 637-64-32-6 word model. Then run `python labs/lab08_counting_cost/lab08.py` and check.
2. Section 3: add up, by hand, the MACs of the first block of the separable CNN. Compare with the printed total.
3. Change the CNN in `cnn()` so the last block has 128 channels. Which design grows faster?
4. Section 4: does the time ratio match the MAC ratio on your laptop? Explain the gap.
5. Use `edgelab.cost` to cost a model of your own: the doorbell's gesture model, or a CNN for 96 × 96 images.

## Results

| Model | Weights | MACs | float32 bytes | int8 bytes |
| --- | --- | --- | --- | --- |
| Word model 637-64-32-6 | | | | |
| Keyword CNN, standard | | | | |
| Keyword CNN, separable | | | | |

| One layer 25 × 20, 32 → 64 | MACs | ms on laptop |
| --- | --- | --- |
| Standard | | |
| Separable | | |
| Ratio | | |

**What you should see:** the word model has 43,110 weights (43 KB in int8). The separable CNN needs about 83% fewer MACs and 86% fewer weights than the standard one. On a laptop the time saving is smaller than the MAC saving.

## Viva questions

1. Why does the first convolution layer usually stay standard, not separable?
2. Derive the ratio 1/c_out + 1/k².
3. Why can fewer MACs fail to give the same speed-up in time?
4. In the word model, which layer holds 95% of the weights? What does that suggest for Labs 13 and 14?

## Exit ticket

Your board has 300 KB of free SRAM. Which of the three models fits weights and activations in int8? Show the numbers.
