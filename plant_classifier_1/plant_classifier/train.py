"""
Plant Classifier — Fine-tune MobileNetV2 on your own plant dataset.
Usage:
    python train.py
"""

import json
import os
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# ─────────────────────────────────────────────
# CONFIG  (edit these to match your setup)
# ─────────────────────────────────────────────
DATA_DIR      = "data"          # folder with train/ and val/ subfolders
IMG_SIZE      = (224, 224)      # MobileNetV2 expects 224×224
BATCH_SIZE    = 32
EPOCHS_HEAD   = 10              # phase 1: train only the top layers
EPOCHS_FINE   = 20              # phase 2: fine-tune last 30 layers
LEARNING_RATE = 1e-4
MODEL_SAVE    = "models/plant_classifier.keras"
TFLITE_SAVE   = "models/plant_classifier.tflite"


# ─────────────────────────────────────────────
# 1. DATA LOADING & AUGMENTATION
# ─────────────────────────────────────────────
def build_data_generators():
    """
    Expects this folder layout:
        data/
          train/
            rose/        ← one folder per plant class
            sunflower/
            fern/
            ...
          val/
            rose/
            sunflower/
            fern/
            ...
    """
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = train_gen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    val_data = val_gen.flow_from_directory(
        os.path.join(DATA_DIR, "val"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    return train_data, val_data


# ─────────────────────────────────────────────
# 2. MODEL BUILDING
# ─────────────────────────────────────────────
def build_model(num_classes: int) -> tf.keras.Model:
    """
    Two-phase transfer learning:
      Phase 1 — freeze the MobileNetV2 base, train only the new head.
      Phase 2 — unfreeze the last 30 layers and fine-tune end-to-end.
    """
    base = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,          # remove ImageNet classifier
        weights="imagenet",
    )
    base.trainable = False          # frozen in phase 1

    inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x       = base(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs), base


# ─────────────────────────────────────────────
# 3. TRAINING CALLBACKS
# ─────────────────────────────────────────────
def get_callbacks(phase: int) -> list:
    return [
        callbacks.ModelCheckpoint(
            MODEL_SAVE,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            verbose=1,
        ),
        callbacks.TensorBoard(log_dir=f"logs/phase{phase}"),
    ]


# ─────────────────────────────────────────────
# 4. PLOTTING
# ─────────────────────────────────────────────
def plot_history(h1, h2=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    # number of phase-1 epochs actually run (EarlyStopping may stop before EPOCHS_HEAD)
    n_head = len(h1.history["accuracy"])
    for metric, ax in zip(["accuracy", "loss"], axes):
        # copy the lists: "+=" on h1's list would modify h1.history in place
        vals     = list(h1.history[metric])
        val_vals = list(h1.history[f"val_{metric}"])
        if h2:
            vals     += h2.history[metric]
            val_vals += h2.history[f"val_{metric}"]
        epochs = range(1, len(vals) + 1)
        ax.plot(epochs, vals,     label="train")
        ax.plot(epochs, val_vals, label="val")
        if h2:
            ax.axvline(n_head, color="gray",
                       linestyle="--", label="fine-tune start")
        ax.set_title(metric.capitalize())
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    print("Saved training_curves.png")
    plt.show()


# ─────────────────────────────────────────────
# 5. TFLITE CONVERSION
# ─────────────────────────────────────────────
def convert_to_tflite(keras_model_path: str, tflite_path: str) -> None:
    """
    Load the best saved Keras model and convert it to TensorFlow Lite.

    Three variants are produced:
      - float32  : full precision, largest file, most accurate (default)
      - float16  : half precision, ~2× smaller, minimal accuracy loss
      - int8 dyn : dynamic-range quantised, ~4× smaller, fastest on mobile
    Only the float32 version is saved by default (TFLITE_SAVE).
    Uncomment the others if you need them.
    """
    print(f"\n📦  Converting {keras_model_path} → TFLite...")
    model = tf.keras.models.load_model(keras_model_path)

    # ── Float32 (default) ───────────────────────────────────────────────
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    size_kb = os.path.getsize(tflite_path) / 1024
    print(f"  ✅  Float32  saved → {tflite_path}  ({size_kb:.0f} KB)")

    # ── Float16 (uncomment to enable) ───────────────────────────────────
    # converter_f16 = tf.lite.TFLiteConverter.from_keras_model(model)
    # converter_f16.optimizations = [tf.lite.Optimize.DEFAULT]
    # converter_f16.target_spec.supported_types = [tf.float16]
    # tflite_f16 = converter_f16.convert()
    # f16_path = tflite_path.replace(".tflite", "_float16.tflite")
    # with open(f16_path, "wb") as f:
    #     f.write(tflite_f16)
    # print(f"  ✅  Float16  saved → {f16_path}  ({os.path.getsize(f16_path)/1024:.0f} KB)")

    # ── Int8 dynamic-range quantisation (uncomment to enable) ───────────
    # converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    # converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    # tflite_int8 = converter_int8.convert()
    # int8_path = tflite_path.replace(".tflite", "_int8.tflite")
    # with open(int8_path, "wb") as f:
    #     f.write(tflite_int8)
    # print(f"  ✅  Int8 dyn saved → {int8_path}  ({os.path.getsize(int8_path)/1024:.0f} KB)")


# ─────────────────────────────────────────────
# 6. EVALUATION  (precision / recall / F1)
# ─────────────────────────────────────────────
def evaluate_model(model_path: str, val_data, class_names: list) -> dict:
    """
    Load the best saved model, predict on the validation set and report
    per-class and aggregate precision, recall and F1-score.
    Also saves a text/JSON report and a confusion-matrix image.
    """
    print("\n📊  Evaluating best model on validation set...")
    model = tf.keras.models.load_model(model_path)

    # val_data was created with shuffle=False, so label order is stable
    val_data.reset()
    probs  = model.predict(val_data, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = val_data.classes

    # ── Per-class report ──
    report_txt = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    print("\n" + report_txt)

    # ── Aggregate scores ──
    results = {}
    for avg in ("macro", "weighted"):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0
        )
        results[avg] = {"precision": p, "recall": r, "f1": f1}
        print(f"  {avg:>8}  precision={p:.4f}  recall={r:.4f}  f1={f1:.4f}")

    # ── Save reports ──
    with open("models/classification_report.txt", "w") as f:
        f.write(report_txt)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    with open("models/classification_report.json", "w") as f:
        json.dump(report_dict, f, indent=2)
    print("  Saved models/classification_report.txt / .json")

    # ── Confusion matrix ──
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) * 0.8)))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    print("  Saved confusion_matrix.png")
    plt.close(fig)

    return results


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────
def main():
    os.makedirs("models", exist_ok=True)

    print("\n📂  Loading data...")
    train_data, val_data = build_data_generators()
    num_classes = len(train_data.class_indices)
    # class_indices is {"rose": 0, "sunflower": 1, ...} — invert to a sorted list
    class_names = [k for k, v in sorted(train_data.class_indices.items(), key=lambda x: x[1])]
    print(f"    Found {num_classes} classes: {class_names}")

    # ── Auto-save class names so predict.py can load them ──
    classes_path = "models/class_names.json"
    with open(classes_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"    Class names saved → {classes_path}")

    model, base = build_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # ── Phase 1: train the head ──────────────
    print("\n🌱  Phase 1: Training new head (base frozen)...")
    h1 = model.fit(
        train_data,
        epochs=EPOCHS_HEAD,
        validation_data=val_data,
        callbacks=get_callbacks(1),
    )

    # ── Phase 2: fine-tune the top layers ────
    print("\n🌿  Phase 2: Fine-tuning last 30 layers...")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    # lower LR for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    h2 = model.fit(
        train_data,
        epochs=EPOCHS_FINE,
        validation_data=val_data,
        callbacks=get_callbacks(2),
    )

    print(f"\n✅  Best Keras model saved to {MODEL_SAVE}")
    convert_to_tflite(MODEL_SAVE, TFLITE_SAVE)
    evaluate_model(MODEL_SAVE, val_data, class_names)
    plot_history(h1, h2)


if __name__ == "__main__":
    main()
