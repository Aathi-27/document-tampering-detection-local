"""
MC Dropout Uncertainty Generator
================================

Offline script.
Runs locally with TensorFlow.
Produces uncertainty metrics as JSON artifacts.

Output:
artifacts/uncertainty/<image_name>.json
"""

# import json
# import numpy as np
# import tensorflow as tf
# from pathlib import Path
# from PIL import Image

# # -----------------------------
# # CONFIG
# # -----------------------------

# MODEL_DIR = "model/1"              # SavedModel directory
# IMAGE_DIR = "images"
# OUTPUT_DIR = Path("artifacts/uncertainty")

# IMG_SIZE = (128, 128)
# N_SAMPLES = 25                     # MC forward passes

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # -----------------------------
# # Utilities
# # -----------------------------

# def load_image(path):
#     img = Image.open(path).convert("RGB")
#     img = img.resize(IMG_SIZE)
#     arr = np.array(img).astype("float32") / 255.0
#     return np.expand_dims(arr, axis=0)

# def enable_dropout(model):
#     for layer in model.layers:
#         if "dropout" in layer.name.lower():
#             layer.trainable = True

# # -----------------------------
# # MC Dropout Core
# # -----------------------------

# def mc_dropout_predict(model, image_tensor, n_samples):
#     preds = []

#     for _ in range(n_samples):
#         prediction = model(image_tensor, training=True)
#         preds.append(float(prediction[0][1]))

#     preds = np.array(preds)

#     return {
#         "mean": float(np.mean(preds)),
#         "std": float(np.std(preds)),
#         "min": float(np.min(preds)),
#         "max": float(np.max(preds))
#     }

# # -----------------------------
# # Main
# # -----------------------------

# def main():
#     print("Loading model...")
#     model = tf.keras.models.load_model(MODEL_DIR, compile=False)
#     enable_dropout(model)

#     images = list(Path(IMAGE_DIR).rglob("*.jpg"))

#     if not images:
#         print("No images found.")
#         return

#     for img_path in images:
#         print(f"Processing: {img_path}")

#         tensor = load_image(img_path)
#         stats = mc_dropout_predict(model, tensor, N_SAMPLES)

#         out_path = OUTPUT_DIR / f"{img_path.stem}.json"
#         with open(out_path, "w") as f:
#             json.dump(stats, f, indent=2)

#     print("MC Dropout uncertainty artifacts generated.")

# if __name__ == "__main__":
#     main()




"""
MC Dropout Uncertainty Artifact Generator
=========================================

Offline script.
Uses TensorFlow.
Produces uncertainty metrics as JSON artifacts.

Output:
artifacts/uncertainty/<artifact_hash>.json
"""

import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

from mc_dropout import MCDropoutUncertainty
from common.artifact_utils import compute_artifact_hash

# -----------------------------
# CONFIG
# -----------------------------

MODEL_DIR = "model/1"
IMAGE_DIR = "images"
OUTPUT_DIR = Path("artifacts/uncertainty")

IMG_SIZE = (128, 128)
NUM_SAMPLES = 30
UNCERTAINTY_THRESHOLD = 0.15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Utilities
# -----------------------------

def load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

# -----------------------------
# Main
# -----------------------------

def main():
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_DIR, compile=False)

    estimator = MCDropoutUncertainty(
        model=model,
        num_samples=NUM_SAMPLES,
        uncertainty_threshold=UNCERTAINTY_THRESHOLD
    )

    for img_path in Path(IMAGE_DIR).rglob("*.jpg"):
        print(f"Processing: {img_path}")

        image_tensor = load_image(img_path)
        mean_prob, std, flag = estimator.estimate(image_tensor)

        artifact = {
            "mean": mean_prob,
            "std": std,
            "flag_manual_review": flag
        }

        artifact_id = compute_artifact_hash(img_path)
        out_path = OUTPUT_DIR / f"{artifact_id}.json"

        with open(out_path, "w") as f:
            json.dump(artifact, f, indent=2)

        print(f"Uncertainty saved → {out_path.name}")

    print("MC Dropout uncertainty artifacts generated.")

if __name__ == "__main__":
    main()