"""
Predict plant species from a single image or a folder of images.
Supports both the Keras model and the TFLite model.

Usage:
    # Use TFLite model (default, recommended for mobile/deployment)
    python predict.py --image path/to/photo.jpg
    python predict.py --folder path/to/photos/

    # Use original Keras model instead
    python predict.py --image path/to/photo.jpg --use-keras
"""

import argparse
import json
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

IMG_SIZE       = (224, 224)
KERAS_PATH     = "models/plant_classifier.keras"
TFLITE_PATH    = "models/plant_classifier.tflite"
CLASSES_FILE   = "models/class_names.json"
TOP_K          = 3


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
def load_class_names() -> list:
    with open(CLASSES_FILE) as f:
        return json.load(f)


def load_keras_model():
    print(f"Loading Keras model from {KERAS_PATH}...")
    return tf.keras.models.load_model(KERAS_PATH)


def load_tflite_interpreter():
    print(f"Loading TFLite model from {TFLITE_PATH}...")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()
    return interpreter


# ─────────────────────────────────────────────
# PREPROCESS
# ─────────────────────────────────────────────
def preprocess(img_path: str) -> np.ndarray:
    img = image.load_img(img_path, target_size=IMG_SIZE)
    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0).astype(np.float32)  # (1, 224, 224, 3)


# ─────────────────────────────────────────────
# INFERENCE — KERAS
# ─────────────────────────────────────────────
def predict_keras(model, img_path: str) -> np.ndarray:
    x = preprocess(img_path)
    return model.predict(x, verbose=0)[0]


# ─────────────────────────────────────────────
# INFERENCE — TFLITE
# ─────────────────────────────────────────────
def predict_tflite(interpreter, img_path: str) -> np.ndarray:
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    x = preprocess(img_path)
    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]["index"])[0]


# ─────────────────────────────────────────────
# DISPLAY RESULTS
# ─────────────────────────────────────────────
def show_results(preds: np.ndarray, class_names: list, img_path: str) -> None:
    top_k = np.argsort(preds)[::-1][:TOP_K]
    print(f"\n🌿  {os.path.basename(img_path)}")
    print("─" * 40)
    for i, idx in enumerate(top_k):
        bar  = "█" * int(preds[idx] * 20)
        rank = "→" if i == 0 else "  "
        print(f"  {rank} {class_names[idx]:<20} {preds[idx]*100:5.1f}%  {bar}")
    print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Plant species predictor")
    parser.add_argument("--image",     type=str,  help="Path to a single image")
    parser.add_argument("--folder",    type=str,  help="Path to a folder of images")
    parser.add_argument("--use-keras", action="store_true",
                        help="Use the Keras model instead of TFLite (default: TFLite)")
    args = parser.parse_args()

    class_names = load_class_names()

    # Pick model backend
    if args.use_keras:
        model = load_keras_model()
        def run(img_path): return predict_keras(model, img_path)
    else:
        interpreter = load_tflite_interpreter()
        def run(img_path): return predict_tflite(interpreter, img_path)

    exts = {".jpg", ".jpeg", ".png", ".webp"}

    if args.image:
        show_results(run(args.image), class_names, args.image)

    elif args.folder:
        imgs = [f for f in os.listdir(args.folder)
                if os.path.splitext(f)[1].lower() in exts]
        if not imgs:
            print("No images found in folder.")
            return
        for fname in sorted(imgs):
            show_results(run(os.path.join(args.folder, fname)), class_names, fname)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
