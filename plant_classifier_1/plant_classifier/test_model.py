"""
Evaluate the trained plant classifier on a held-out TEST set and plot results.

Expected folder layout (same as train/ and val/):
    data/
      test/
        rose/
        sunflower/
        fern/
        ...

Usage:
    # TFLite model (default)
    python test_model.py

    # Keras model
    python test_model.py --use-keras

    # Custom test folder / output folder
    python test_model.py --test-dir data/test --out-dir results

Outputs (in --out-dir, default "results/"):
    test_summary.png            <- one-page dashboard of all graphs
    confusion_matrix.png        <- counts + row-normalised
    per_class_metrics.png       <- precision / recall / F1 per class
    confidence_distribution.png <- confidence of correct vs wrong predictions
    test_report.txt / .json     <- full classification report + overall metrics
    misclassified.csv           <- every wrong prediction (file, true, predicted, conf)
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")  # no display needed; images are saved to disk
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32
KERAS_PATH   = "models/plant_classifier.keras"
TFLITE_PATH  = "models/plant_classifier.tflite"
CLASSES_FILE = "models/class_names.json"
TOP_K        = 3


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
def load_class_names() -> list:
    with open(CLASSES_FILE) as f:
        return json.load(f)


def build_test_generator(test_dir: str, class_names: list):
    """Same preprocessing as validation: rescale only, no augmentation, no shuffle."""
    gen = ImageDataGenerator(rescale=1.0 / 255)
    return gen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=class_names,   # force the same label order used in training
        shuffle=False,
    )


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
def predict_keras(test_data) -> np.ndarray:
    print(f"Loading Keras model from {KERAS_PATH}...")
    model = tf.keras.models.load_model(KERAS_PATH)
    test_data.reset()
    return model.predict(test_data, verbose=1)


def predict_tflite(test_data) -> np.ndarray:
    print(f"Loading TFLite model from {TFLITE_PATH}...")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()
    in_idx  = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    test_data.reset()
    probs = []
    for i in range(len(test_data)):          # one pass over the dataset
        batch_x, _ = test_data[i]
        for x in batch_x:                    # TFLite model expects batch size 1
            interpreter.set_tensor(in_idx, np.expand_dims(x, 0).astype(np.float32))
            interpreter.invoke()
            probs.append(interpreter.get_tensor(out_idx)[0].copy())
        print(f"  batch {i + 1}/{len(test_data)}", end="\r")
    print()
    return np.array(probs)


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
def compute_metrics(y_true, y_pred, probs, class_names) -> dict:
    n = len(class_names)
    labels = list(range(n))

    top_k = min(TOP_K, n)
    topk_idx = np.argsort(probs, axis=1)[:, ::-1][:, :top_k]
    topk_acc = float(np.mean([t in row for t, row in zip(y_true, topk_idx)]))

    overall = {
        "num_images": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        f"top{top_k}_accuracy": topk_acc,
    }
    for avg in ("macro", "weighted"):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0
        )
        overall[avg] = {"precision": float(p), "recall": float(r), "f1": float(f1)}

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        c: {"precision": float(p[i]), "recall": float(r[i]),
            "f1": float(f1[i]), "support": int(support[i])}
        for i, c in enumerate(class_names)
    }
    return {"overall": overall, "per_class": per_class}


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
def draw_confusion(ax, cm, class_names, normalize: bool):
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        data = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
        title, vmax = "Confusion Matrix (row-normalised)", 1.0
    else:
        data, title, vmax = cm, "Confusion Matrix (counts)", max(cm.max(), 1)

    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = f"{data[i, j]:.2f}" if normalize else f"{int(data[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if data[i, j] > vmax / 2 else "black")


def draw_per_class(ax, per_class, class_names):
    x = np.arange(len(class_names))
    w = 0.27
    for k, (m, color) in enumerate([("precision", "#4C72B0"),
                                    ("recall", "#55A868"),
                                    ("f1", "#C44E52")]):
        vals = [per_class[c][m] for c in class_names]
        ax.bar(x + (k - 1) * w, vals, w, label=m.upper() if m == "f1" else m.capitalize(),
               color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class Precision / Recall / F1")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)


def draw_confidence(ax, conf, correct):
    bins = np.linspace(0, 1, 21)
    ax.hist(conf[correct],  bins=bins, alpha=0.7, label=f"Correct ({correct.sum()})",
            color="#55A868")
    ax.hist(conf[~correct], bins=bins, alpha=0.7, label=f"Wrong ({(~correct).sum()})",
            color="#C44E52")
    ax.set_xlabel("Model confidence (top-1 probability)")
    ax.set_ylabel("Number of images")
    ax.set_title("Confidence: correct vs wrong predictions")
    ax.legend()
    ax.grid(alpha=0.3)


def draw_overall(ax, overall):
    names  = ["Accuracy"]
    values = [overall["accuracy"]]
    for k in overall:
        if k.endswith("_accuracy"):
            names.append(k.replace("_accuracy", "").replace("top", "Top-") + " acc")
            values.append(overall[k])
    names  += ["Macro F1", "Weighted F1"]
    values += [overall["macro"]["f1"], overall["weighted"]["f1"]]
    bars = ax.bar(names, values, color="#8172B2")
    ax.set_ylim(0, 1.1)
    ax.set_title("Overall test-set scores")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v*100:.1f}%",
                ha="center", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")


def save_plots(out_dir, cm, class_names, metrics, conf, correct):
    n = len(class_names)
    side = max(6, n * 0.9)

    # 1) confusion matrices (counts + normalised)
    fig, axes = plt.subplots(1, 2, figsize=(side * 2 + 2, side))
    draw_confusion(axes[0], cm, class_names, normalize=False)
    draw_confusion(axes[1], cm, class_names, normalize=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=130)
    plt.close(fig)

    # 2) per-class metrics
    fig, ax = plt.subplots(figsize=(max(7, n * 1.0), 5))
    draw_per_class(ax, metrics["per_class"], class_names)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "per_class_metrics.png"), dpi=130)
    plt.close(fig)

    # 3) confidence distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    draw_confidence(ax, conf, correct)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confidence_distribution.png"), dpi=130)
    plt.close(fig)

    # 4) one-page dashboard
    fig = plt.figure(figsize=(max(16, n * 1.6), 12))
    gs = fig.add_gridspec(2, 2)
    draw_overall(fig.add_subplot(gs[0, 0]), metrics["overall"])
    draw_per_class(fig.add_subplot(gs[0, 1]), metrics["per_class"], class_names)
    draw_confusion(fig.add_subplot(gs[1, 0]), cm, class_names, normalize=True)
    draw_confidence(fig.add_subplot(gs[1, 1]), conf, correct)
    fig.suptitle("Plant Classifier — Test Set Results", fontsize=16, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "test_summary.png"), dpi=130)
    plt.close(fig)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Evaluate plant classifier on the test set")
    parser.add_argument("--test-dir", type=str, default="data/test",
                        help="Folder with one sub-folder per class (default: data/test)")
    parser.add_argument("--out-dir", type=str, default="results",
                        help="Where to save graphs and reports (default: results)")
    parser.add_argument("--use-keras", action="store_true",
                        help="Use the Keras model instead of TFLite")
    args = parser.parse_args()

    if not os.path.isdir(args.test_dir):
        raise SystemExit(f"Test folder not found: {args.test_dir}\n"
                         f"Create it with one sub-folder per class, e.g. {args.test_dir}/rose/")
    os.makedirs(args.out_dir, exist_ok=True)

    class_names = load_class_names()
    test_data = build_test_generator(args.test_dir, class_names)
    if test_data.samples == 0:
        raise SystemExit("No images found in the test folder.")

    probs = predict_keras(test_data) if args.use_keras else predict_tflite(test_data)

    y_true  = test_data.classes
    y_pred  = np.argmax(probs, axis=1)
    conf    = probs[np.arange(len(probs)), y_pred]
    correct = y_true == y_pred

    # ── metrics ──
    labels = list(range(len(class_names)))
    metrics = compute_metrics(y_true, y_pred, probs, class_names)
    report_txt = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        digits=4, zero_division=0,
    )

    o = metrics["overall"]
    print("\n" + report_txt)
    print(f"Test images : {o['num_images']}")
    print(f"Accuracy    : {o['accuracy']*100:.2f}%")
    for k, v in o.items():
        if k.endswith("_accuracy"):
            print(f"{k:<12}: {v*100:.2f}%")
    print(f"Macro F1    : {o['macro']['f1']:.4f}")
    print(f"Weighted F1 : {o['weighted']['f1']:.4f}")

    # ── save reports ──
    with open(os.path.join(args.out_dir, "test_report.txt"), "w") as f:
        f.write(report_txt)
    with open(os.path.join(args.out_dir, "test_report.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ── misclassified list ──
    with open(os.path.join(args.out_dir, "misclassified.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "true_class", "predicted_class", "confidence"])
        for i in np.where(~correct)[0]:
            w.writerow([test_data.filepaths[i], class_names[y_true[i]],
                        class_names[y_pred[i]], f"{conf[i]:.4f}"])

    # ── graphs ──
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    save_plots(args.out_dir, cm, class_names, metrics, conf, correct)

    print(f"\n✅  Saved graphs and reports to '{args.out_dir}/':")
    for name in ("test_summary.png", "confusion_matrix.png", "per_class_metrics.png",
                 "confidence_distribution.png", "test_report.txt", "test_report.json",
                 "misclassified.csv"):
        print(f"   - {name}")


if __name__ == "__main__":
    main()
