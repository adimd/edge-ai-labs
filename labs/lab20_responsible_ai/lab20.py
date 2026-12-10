# %% [markdown]
# # Lab 20: Responsible edge AI
# 1. Does the word model work equally well for lower and higher voices?
# 2. Does compression make the gap worse? Does noise?
# 3. One fix, measured.
# 4. A privacy audit: what leaves the doorbell?
# 5. A model card for what you built.

# %% Setup
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, features as F, nn, quant, utils  # noqa: E402

OUT = utils.results_dir(__file__)
N = 20 if utils.FAST else 80
E = utils.epochs(40, 3)
GROUP_NAMES = {0: "lower voices", 1: "higher voices"}

# %% 1. Training data with few higher voices; a balanced test set
utils.header("1. Train on data where only 10% of speakers have higher voices")
a_tr, y_tr, g_tr = data.make_word_dataset(N, seed=11, group_mix=0.10, snr_range=(-6, 20))
a_te, y_te, g_te = data.make_word_dataset(N // 2, seed=12, group_mix=0.5, snr_range=(-6, 20))
X_tr, X_te = F.mfcc_batch(a_tr), F.mfcc_batch(a_te)
mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
Z_tr, Z_te = (X_tr - mu) / sd, (X_te - mu) / sd
print(f"  training clips: {np.sum(g_tr == 0)} lower, {np.sum(g_tr == 1)} higher;"
      f" test clips: {np.sum(g_te == 0)} lower, {np.sum(g_te == 1)} higher")


def by_group(pred, y=y_te, g=g_te):
    accs = [float(np.mean(pred[g == k] == y[g == k])) for k in (0, 1)]
    return accs + [accs[0] - accs[1]]


model = nn.MLP([637, 64, 32, 6])
nn.train(model, Z_tr, y_tr, epochs=E)

# %% 2. Compression and the gap
utils.header("2. Accuracy per group, before and after compression")
rows = [["float32"] + by_group(model.predict(Z_te))]
for bits in [8, 4, 2]:
    q = quant.QuantizedMLP.from_float(model, Z_tr[:100], w_bits=bits)
    rows.append([f"int{bits} PTQ"] + by_group(q.predict(Z_te)))
pruned = model.copy()
allw = np.concatenate([np.abs(w).ravel() for w in pruned.W])
thr = np.quantile(allw, 0.95)
pruned.masks = [(np.abs(w) > thr).astype(np.float32) for w in pruned.W]
rows.append(["95% pruned, no fine-tune"] + by_group(pruned.predict(Z_te)))
utils.table(rows, ["model", GROUP_NAMES[0], GROUP_NAMES[1], "gap (lower - higher)"])
print("  Overall accuracy can hide a group that is served much worse.")

# %% 3. Noise and the gap
utils.header("3. Accuracy per group at different noise levels")
rows = []
for snr in [20, 10, 0, -6, -10]:
    a_n, y_n, g_n = data.make_word_dataset(N // 2, seed=13, group_mix=0.5, snr_db=snr)
    pred = model.predict((F.mfcc_batch(a_n) - mu) / sd)
    rows.append([snr] + by_group(pred, y_n, g_n))
utils.table(rows, ["SNR (dB)", GROUP_NAMES[0], GROUP_NAMES[1], "gap (lower - higher)"])

# %% 4. A fix: collect more higher voices (here: rebalance the training data)
utils.header("4. Fix: train on balanced data, measure again")
a_b, y_b, g_b = data.make_word_dataset(N, seed=14, group_mix=0.5, snr_range=(-6, 20))
X_b = F.mfcc_batch(a_b)
mu_b, sd_b = X_b.mean(0), X_b.std(0) + 1e-6
fixed = nn.MLP([637, 64, 32, 6])
nn.train(fixed, (X_b - mu_b) / sd_b, y_b, epochs=E)
Zb_te = (X_te - mu_b) / sd_b
q_fixed = quant.QuantizedMLP.from_float(fixed, (X_b[:100] - mu_b) / sd_b, w_bits=8)
utils.table([["before (10% higher voices), int8"] + by_group(
                 quant.QuantizedMLP.from_float(model, Z_tr[:100]).predict(Z_te)),
             ["after (50% higher voices), int8"] + by_group(q_fixed.predict(Zb_te))],
            ["model", GROUP_NAMES[0], GROUP_NAMES[1], "gap (lower - higher)"])

# %% 5. Privacy audit: what leaves the doorbell per day?
utils.header("5. Privacy audit: bytes per day that could leave the doorbell")
day = 24 * 3600
rows = [
    ["raw audio, 16 kHz int16", 16000 * 2 * day, "voices, conversations, everything near the door"],
    ["MFCC features, float32", 49 * 13 * 4 * day, "a rough voice print; speech is hard but not impossible to recover"],
    ["word and gesture decisions", 2_000, "when someone came and what they asked for"],
]
utils.table([[r[0], r[1], r[1] / 1e6, r[2]] for r in rows], ["what is sent", "bytes per day", "MB per day", "what it reveals"])
print("  The doorbell project sends only decisions (about 2 KB a day from about 10 MB streamed in).")
print("  Data minimisation: collect and send only what the purpose needs.")

# %% 6. A model card
acc_int8 = by_group(q_fixed.predict(Zb_te))
card = f"""# Model card: doorbell word model (int8)

## What it does
Recognises six spoken commands ({", ".join(data.WORDS)}) from one second of audio, on an ESP32-S3.

## Data
Synthetic speech, two voice groups, balanced 50/50 after the fix in Lab 20. Noise from -6 to 20 dB SNR.
Not tested on real recordings, children's voices, accents or languages other than the synthetic set.

## Performance (balanced test set, int8)
- lower voices: {acc_int8[0]:.3f}
- higher voices: {acc_int8[1]:.3f}
- gap: {acc_int8[2]:+.3f}

## Compression
int8 post-training quantisation, per-channel weights, {q_fixed.size_bytes():,} bytes.

## Privacy
Runs on the device. Only the decision leaves it, not audio or features.

## Known limits and risks
- Accuracy falls in heavy noise (see Lab 20, section 3).
- A command can be missed or a false one detected: urgent requests must not depend on it alone.
- Re-check per-group accuracy after any change to the model or its compression.
"""
(OUT / "model_card.md").write_text(card)
print(f"\n  wrote {OUT / 'model_card.md'}: edit it with your own numbers and limits")
