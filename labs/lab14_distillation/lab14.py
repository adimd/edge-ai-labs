# %% [markdown]
# # Lab 14: Knowledge distillation
# A big teacher network trains a tiny student. Look at what soft targets carry,
# then compare a student trained alone with students trained by the teacher.

# %% Setup
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edgelab import data, nn, utils  # noqa: E402

OUT = utils.results_dir(__file__)
SEEDS = range(2 if utils.FAST else 5)
STUDENT = [64, 16, 10]
N_LABELLED = 60          # labels the student's team has; the rest of the training images are unlabelled

# %% 1. The teacher
utils.header("1. Teacher: 64-256-128-10, trained in the cloud on 600 labelled images")
X_all, y_all, Xv, yv, Xte, yte = data.load_digits_split()
XA, yA = X_all[:600], y_all[:600]          # the teacher's labelled data
XB = X_all[600:]                           # new images, never labelled, never seen by the teacher
teacher = nn.MLP([64, 256, 128, 10])
nn.train(teacher, XA, yA, epochs=utils.epochs(40, 3))
Xtr, ytr = XA, yA
t_logits = teacher.forward(XA)
print(f"  teacher: {teacher.n_params():,} weights, test accuracy {teacher.accuracy(Xte, yte):.3f}")
print(f"  student: {nn.MLP(STUDENT).n_params():,} weights ({nn.MLP(STUDENT).n_params() / teacher.n_params():.1%} of the teacher)")

# %% 2. What soft targets carry
utils.header("2. The teacher's probabilities for one image of a 3, at different temperatures")
i = int(np.where(ytr == 3)[0][0])
rows = []
for T in [1, 2, 4, 8]:
    p = nn.softmax(t_logits[i:i + 1], T)[0]
    top = np.argsort(p)[::-1][:3]
    rows.append([T] + [f"{d}: {p[d]:.3f}" for d in top])
utils.table(rows, ["T", "most likely", "second", "third"])
print("  At T = 1 the answer looks certain. Raising T shows which other digits this 3")
print("  resembles: 'dark knowledge' that a one-hot label does not carry.")

fig, ax = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
for k, T in enumerate([1, 2, 4, 8]):
    ax[k].bar(range(10), nn.softmax(t_logits[i:i + 1], T)[0], color="#4a7bd0")
    ax[k].set(title=f"T = {T}", xticks=range(10))
ax[0].set_ylabel("probability")
utils.save_fig(fig, OUT / "soft_targets.png")

# %% 3. Students
utils.header(f"3. Students ({len(list(SEEDS))} seeds each, mean test accuracy)")
X_mixed = np.concatenate([XA[:N_LABELLED], XB])          # 60 labelled + the unlabelled transfer set
tB = teacher.forward(XB)
t_mixed = np.concatenate([t_logits[:N_LABELLED], tB])
y_mixed = np.concatenate([yA[:N_LABELLED], tB.argmax(1)])  # true labels where we have them
print(f"  the teacher labels the {len(XB)} new images; it gets "
      f"{np.mean(tB.argmax(1) == y_all[600:]):.1%} of them right")
E = utils.epochs(60, 3)


def student(X, y, epochs, seed, **kd):
    s = nn.MLP(STUDENT, seed=seed)
    nn.train(s, X, y, epochs=epochs, seed=seed, **kd)
    return s.accuracy(Xte, yte)


results = {
    f"alone, {N_LABELLED} labelled images": [student(Xtr[:N_LABELLED], ytr[:N_LABELLED], 4 * E, s) for s in SEEDS],
    f"alone, all {len(ytr)} teacher images labelled": [student(Xtr, ytr, E, s) for s in SEEDS],
    "same data as teacher, soft targets T=4": [student(Xtr, ytr, E, s, teacher_logits=t_logits, T=4, alpha=0.5)
                                               for s in SEEDS],
    "60 labelled + teacher labels new images (hard)": [student(X_mixed, y_mixed, E, s) for s in SEEDS],
}
for T in [1, 2, 4, 8]:
    results[f"60 labelled + teacher, soft T={T}"] = [
        student(X_mixed, y_mixed, E, s, teacher_logits=t_mixed, T=T, alpha=0.2) for s in SEEDS]
utils.table([[k, np.mean(v), np.std(v)] for k, v in results.items()], ["student", "accuracy", "spread (std)"])
print("\n  The big win: a teacher can label data nobody labelled (a 'transfer set').")
print("  On this easy task, soft targets add little over hard teacher labels;")
print("  on harder tasks with many similar classes they help more.")
