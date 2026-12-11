"""The predeclared error example and the first training item in each class."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

CLASSES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
DISPLAY = {"adam": "Adam", "adamw": "AdamW"}
FIRST_SEED = 1171

def require(ok, message):
    if not ok:
        raise ValueError(message)

def checked_predictions(truth, predictions, row):
    p = np.asarray(predictions)
    require(p.shape == truth.shape == (10000,) and p.dtype.kind in "iu",
            "Expected 10,000 integer predictions in official order")
    require(np.all((p >= 0) & (p < 10)), "Class outside 0 through 9")
    cm = np.bincount(10 * truth + p, minlength=100).reshape(10, 10)
    correct = int(np.count_nonzero(p == truth))
    require(cm.tolist() == row["test_confusion"], "Stored confusion differs from predictions")
    require(int(cm.trace()) == correct == row["test_correct"] and
            row["test_accuracy"] == correct / len(truth), "Stored test accuracy differs")
    return p, cm


def first_examples(truth, p, cm):
    pairs = sorted(((i, j) for i in range(10) for j in range(10) if i != j),
                   key=lambda pair: (-int(cm[pair]), *pair))[:3]
    for rank, (i, j) in enumerate(pairs, 1):
        indices = np.flatnonzero((truth == i) & (p == j))
        require(len(indices) == int(cm[i, j]), "Directed pair count differs")
        yield rank, i, j, int(cm[i, j]), indices[:4]



def render(records, out, runs):
    examples_index = json.loads((records / "image_indices.json").read_text())
    with Image.open(records / "image_tiles.png") as sheet:
        require(sheet.mode == "L" and sheet.size == (28, 28 * len(examples_index)), "Unexpected image strip")
        tiles = np.asarray(sheet).reshape(-1, 28, 28).astype(np.float32) / 255
    pixels = {}
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for tile, item in zip(tiles, examples_index):
        if item["split"] == "train":
            cls = item["true_class"]
            ax = axes.flat[cls]
            ax.imshow(tile, cmap="gray", vmin=0, vmax=1)
            ax.set_title(CLASSES[cls], fontsize=10)
            ax.axis("off")
        else:
            pixels[item["index"]] = tile
    fig.suptitle("Fashion-MNIST: one example from each class (official training file)")
    fig.tight_layout()
    fig.savefig(out / "fashion_mnist_examples.png", dpi=170)
    plt.close(fig)
    with (records / "error_predictions.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    require([int(r["index"]) for r in predictions] == list(range(10000)), "Unexpected test order")
    truth = np.array([int(r["true"]) for r in predictions])
    checks = {o: checked_predictions(truth, [int(r[o]) for r in predictions], runs[o]) for o in DISPLAY}
    examples = []
    fig, axes = plt.subplots(6, 4, figsize=(9.2, 12))
    fig.subplots_adjust(left=.29, right=.98, top=.89, bottom=.035, wspace=.08, hspace=.37)
    fig.suptitle("Which items did the large CNN misclassify?", fontsize=18, y=.98)
    fig.text(.5, .948, "Fashion-MNIST official test set  |  Validation-selected rates  |  Initialization 1171",
             ha="center", fontsize=10)
    fig.text(.5, .924, "Each row shows the earliest test images in one of the three most frequent errors.",
             ha="center", fontsize=10)
    for section, (optimizer, (pred, cm)) in enumerate(checks.items()):
        row = runs[optimizer]
        other = "adamw" if optimizer == "adam" else "adam"
        for rank, i, j, count, indices in first_examples(truth, pred, cm):
            axs = axes[3 * section + rank - 1]
            pos = axs[0].get_position()
            fig.text(.035, pos.y0 + pos.height * .72,
                     f"{DISPLAY[optimizer]}   |   Error {rank}", weight="bold", fontsize=11)
            fig.text(.035, pos.y0 + pos.height * .4,
                     f"{CLASSES[i]} → {CLASSES[j]}\n{count} of 1,000 true {CLASSES[i]}",
                     fontsize=9, linespacing=1.7)
            for ax in axs:
                ax.axis("off")
            for ax, idx in zip(axs, indices):
                index = int(idx)
                other_class = int(checks[other][0][index])
                examples.append(dict(optimizer=optimizer, model="cnn_large", budget=5,
                    learning_rate=row["learning_rate"], init_seed=FIRST_SEED, order_seed=row["order_seed"],
                    setting_id=row["setting_id"], pair_rank=rank, pair_count=count, test_index_zero_based=index,
                    true_class_id=i, true_class=CLASSES[i], predicted_class_id=j, predicted_class=CLASSES[j],
                    other_optimizer=other, other_predicted_class_id=other_class,
                    other_predicted_class=CLASSES[other_class]))
                ax.imshow(pixels[index], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_title(f"Index {index}", fontsize=9, pad=2)
            print(f"{DISPLAY[optimizer]} {CLASSES[i]} -> {CLASSES[j]}: {count}, indices {indices.tolist()}")
    with (out / "error_examples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(examples[0]))
        writer.writeheader()
        writer.writerows(examples)
    fig.savefig(out / "error_examples.png", dpi=150, facecolor="white")
    plt.close(fig)
    a, w = checks["adam"][0], checks["adamw"][0]
    return dict(predictions_equal=int(np.count_nonzero(a == w)),
                only_adam_correct=int(np.count_nonzero((a == truth) & (w != truth))),
                only_adamw_correct=int(np.count_nonzero((w == truth) & (a != truth))))
