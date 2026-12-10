# Lab 16: Converting with LiteRT

**Block E, Deployment and measurement** · Laptop or Google Colab · About 2 hours · Leads into Lab 17

## Aim

Use the industry toolchain, LiteRT (the new name for TensorFlow Lite), to convert a Keras model three ways, run each file with the LiteRT interpreter, and recognise inside it the same scales and zero points you computed by hand in Labs 10 and 11.

**Hand in:** the size and accuracy table, the quantisation-parameter table, your comparison with Lab 11, and the exit ticket.

## Theory

The LiteRT converter turns a trained model into a `.tflite` flatbuffer: the graph, the weights and the quantisation parameters in one file that a small runtime (LiteRT for Microcontrollers on the ESP32-S3) can run.

| Conversion | Weights | Activations | Runs on an MCU int8 kernel |
| --- | --- | --- | --- |
| float32 | float32 | float32 | No |
| Dynamic range | int8 | float32 (quantised on the fly) | No |
| Full integer | int8 | int8, from a representative dataset | Yes |

Full-integer conversion needs a **representative dataset**: about 100 real inputs, used exactly like the calibration in Lab 11.

**Worked example.** The word model has 43,110 parameters. In float32 that is 172 KB; the float `.tflite` file is a little larger (graph and metadata). In int8 the weights are 43 KB, with int32 biases and per-channel scales on top.

## Procedure

1. Install once: `pip install tensorflow ai-edge-litert` (or open a Colab notebook and upload this repo). Then run `python labs/lab16_litert/lab16.py`. Ignore TensorFlow's log messages.
2. Section 3: fill in the size and accuracy table. Why is dynamic range almost the same size as full integer?
3. Section 4: find the input tensor's scale and zero point. Compare them with the input scale printed in Lab 11 section 2. Why are they the same?
4. Section 5: the converter's weight scales match `edgelab.quant` exactly. Explain why.
5. Open `results/word_full_integer_int8.tflite` in [Netron](https://netron.app) to see the graph.
6. Extension: change `representative_data` to use only 1 example. What happens to accuracy?

## Results

| Conversion | .tflite bytes | Test accuracy |
| --- | --- | --- |
| float32 | | |
| Dynamic range | | |
| Full integer int8 | | |

| Tensor | Type | Scales | First scale | First zero point |
| --- | --- | --- | --- | --- |
| Input | | | | |
| First-layer weights | | | | |
| First hidden activation | | | | |
| Output | | | | |

**What you should see:** about 174 KB for float32 and about 47 KB for both int8 versions, with accuracy within a clip or two of float. The input scale and zero point match Lab 11's calibration, and the weight scales match `edgelab` exactly.

## Viva questions

1. Why can't the dynamic-range model run on an int8-only microcontroller kernel?
2. What does the representative dataset do, and what happens if it is not representative?
3. Why does the output tensor have a non-zero zero point?
4. Why set the input and output types to int8 for a microcontroller?

## Exit ticket

List the three numbers your board code needs to turn a float MFCC vector into the model's int8 input, and where you find them in the `.tflite` file.

> Tested with TensorFlow 2.22 and ai-edge-litert 2.4. If `ai_edge_litert` is not installed, the script falls back to `tf.lite.Interpreter`.
