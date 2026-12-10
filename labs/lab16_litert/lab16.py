# %% [markdown]
# # Lab 16: Converting with LiteRT (TensorFlow Lite)
# Build the word model in Keras, convert it three ways with the LiteRT converter,
# run each with the LiteRT interpreter, and read the int8 scales and zero points.
# Needs: pip install tensorflow ai-edge-litert   (or run it in Google Colab)

# %% Setup
import os
import pathlib
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, features as F, quant, utils  # noqa: E402

import tensorflow as tf  # noqa: E402

try:                                    # the LiteRT interpreter (new name of the TFLite interpreter)
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                     # older setups: the copy inside TensorFlow
    Interpreter = tf.lite.Interpreter

OUT = utils.results_dir(__file__)
tf.random.set_seed(0)

# %% 1. Data and a Keras model
utils.header("1. Train the 637-64-32-6 word model in Keras")
audio, y, g = data.make_word_dataset(20 if utils.FAST else 80, seed=4, snr_db=0)
X = F.mfcc_batch(audio)
Xtr, ytr, Xte, yte = data.split(X, y)
Xtr, Xte = [a.astype(np.float32) for a in F.standardise(Xtr, Xte)]
model = tf.keras.Sequential([
    tf.keras.Input(shape=(637,)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(6),
])
model.compile(optimizer=tf.keras.optimizers.Adam(3e-3),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.fit(Xtr, ytr, epochs=utils.epochs(40, 3), batch_size=64, verbose=0)
print(f"  Keras test accuracy {model.evaluate(Xte, yte, verbose=0)[1]:.3f}")


# %% 2. Three conversions
def representative_data():
    """Calibration examples for full-integer quantisation (about 100 is plenty)."""
    for x in Xtr[:100]:
        yield [x[None, :]]


utils.header("2. Convert: float32, dynamic range, full integer")
flat = {}
conv = tf.lite.TFLiteConverter.from_keras_model(model)
flat["float32"] = conv.convert()

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]                  # int8 weights, float activations
flat["dynamic range"] = conv.convert()

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative_data
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8                              # the board gets int8 in, int8 out
conv.inference_output_type = tf.int8
flat["full integer int8"] = conv.convert()

for name, b in flat.items():
    (OUT / f"word_{name.replace(' ', '_')}.tflite").write_bytes(b)


# %% 3. Run each with the interpreter
def run(model_bytes, X):
    it = Interpreter(model_content=model_bytes)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    preds = []
    for x in X:
        x = x[None, :]
        if inp["dtype"] == np.int8:                              # quantise the input ourselves
            s, z = inp["quantization"]
            x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], x)
        it.invoke()
        preds.append(it.get_tensor(out["index"])[0].argmax())
    return float(np.mean(np.array(preds) == yte)), it


utils.header("3. Size and accuracy of each file")
rows, interps = [], {}
for name, b in flat.items():
    acc, interps[name] = run(b, Xte)
    rows.append([name, len(b), acc])
utils.table(rows, ["conversion", ".tflite bytes", "test accuracy"])
print("  The file also holds the graph and metadata, so it is a little larger than the weights alone.")

# %% 4. Read the quantisation parameters
utils.header("4. Inside the int8 model: scale and zero point of each tensor")
it = interps["full integer int8"]
rows = []
for t in it.get_tensor_details():
    qp = t["quantization_parameters"]
    if len(qp["scales"]) == 0:
        continue
    sc = qp["scales"]
    rows.append([t["name"][:42], str(t["dtype"].__name__), "x".join(str(int(v)) for v in t["shape"]), len(sc),
                 float(sc[0]), int(qp["zero_points"][0])])
utils.table(rows, ["tensor", "type", "shape", "scales", "first scale", "first zero point"])
print("  Weight tensors have one scale per output channel and zero point 0 (symmetric);")
print("  activations have one scale and a zero point (asymmetric): the same scheme as Lab 11.")

# %% 5. Compare with our own quantiser
utils.header("5. Compare with edgelab's own quantiser on the same weights")
W0 = model.layers[0].get_weights()[0]
ours = quant.symmetric_scale(W0, 8, axis=0)
theirs = next(t["quantization_parameters"]["scales"] for t in it.get_tensor_details()
              if len(t["quantization_parameters"]["scales"]) == 64 and len(t["shape"]) == 2)
print(f"  first-layer weight scales: largest relative difference {np.max(np.abs(ours - theirs) / theirs):.2e}")
