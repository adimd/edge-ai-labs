# %% [markdown]
# # Lab 4: Is a neural network needed?
# The same gesture task four ways: a hand-written rule, k-nearest neighbours,
# a decision tree and a small neural network. Compare accuracy, size and speed.

# %% Setup
import pathlib
import sys

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, features as F, nn, utils  # noqa: E402

NOISE = 0.25          # try 0.05 and 0.5 too

# %% 1. Data: IMU windows -> 30 features each
utils.header("1. Gesture data and features")
G, y = data.make_gesture_dataset(40 if utils.FAST else 100, noise=NOISE)
X = F.imu_feature_batch(G)
Xtr, ytr, Xte, yte = data.split(X, y)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
print(f"  {len(Xtr)} training and {len(Xte)} test windows, {X.shape[1]} features, gestures: {data.GESTURES}")
# feature index helpers: block * 6 + axis, blocks = mean, std, min, max, energy; axes = ax ay az gx gy gz
MEAN, STD, MIN, MAX, ENERGY = 0, 6, 12, 18, 24
AX, AY, AZ, GX, GY, GZ = range(6)


# %% 2. A rule written by hand
def rule(f):
    if f[MAX + AZ] > 1.8:
        return 1                              # knock: sharp spike on z
    if f[MEAN + AY] > 0.25:
        return 2                              # tilt: gravity moves to y
    if f[STD + GZ] > 0.9:
        return 0                              # wave: rotation back and forth about z
    if f[MEAN + GZ] > 0.3:
        return 3                              # circle: steady rotation about z
    if f[MAX + AX] - f[MIN + AX] > 1.2:
        return 4                              # swipe: big push and pull on x
    return 5                                  # idle


# %% 3. Train the four models
utils.header("2. Train and compare")
knn = KNeighborsClassifier(n_neighbors=5).fit(Ztr, ytr)
tree = DecisionTreeClassifier(max_depth=6, random_state=0).fit(Xtr, ytr)
mlp = nn.MLP([30, 32, 6])
nn.train(mlp, Ztr, ytr, epochs=utils.epochs(80, 5))

one = Xte[0]
models = {
    "hand-written rule": (lambda Xb: np.array([rule(f) for f in Xb]), Xte,
                          5 * 8, lambda: rule(one)),
    "k-NN (k=5)": (knn.predict, Zte, Ztr.size * 4 + ytr.size, lambda: knn.predict(Zte[:1])),
    "decision tree": (tree.predict, Xte, tree.tree_.node_count * (2 + 4 + 2 * 2),
                      lambda: tree.predict(Xte[:1])),
    "MLP 30-32-6": (mlp.predict, Zte, mlp.n_params() * 4, lambda: mlp.predict(Zte[:1])),
}
rows = []
for name, (pred, Xe, nbytes, one_call) in models.items():
    acc = float((pred(Xe) == yte).mean())
    ms = utils.timeit(one_call, repeats=30)
    rows.append([name, acc, nbytes, ms])
utils.table(rows, ["model", "test accuracy", "model bytes (approx.)", "ms per window on laptop"])
print("  k-NN stores every training example; the tree stores one test per node;")
print("  the MLP stores its weights (float32 here, int8 after Block D).")

# %% 4. Look inside the tree
utils.header("3. The tree is readable rules")
names = [f"{s}_{a}" for s in ["mean", "std", "min", "max", "energy"] for a in ["ax", "ay", "az", "gx", "gy", "gz"]]
print(export_text(tree, feature_names=names, max_depth=3))
