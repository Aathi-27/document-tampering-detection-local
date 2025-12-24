"""
Patch Localization Artifact Generator
=====================================

Offline script.
Uses TensorFlow.
Generates patch-level heatmaps as .npy files.

Output:
artifacts/patch/<image_name>.npy
"""

# import numpy as np
# import tensorflow as tf
# from pathlib import Path
# from PIL import Image
# from patch_localization import PatchLocalizer

# # -----------------------------
# # CONFIG
# # -----------------------------

# MODEL_DIR = "model/1"          # Must be saved via model.save()
# IMAGE_DIR = "images"
# OUTPUT_DIR = Path("artifacts/patch")
# IMG_SIZE = (128, 128)

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # -----------------------------
# # Utilities
# # -----------------------------

# def load_image(path):
#     img = Image.open(path).convert("RGB")
#     img = img.resize(IMG_SIZE)
#     arr = np.array(img).astype("float32") / 255.0
#     return arr

# # -----------------------------
# # Main
# # -----------------------------

# def main():
#     print("Loading model...")
#     model = tf.keras.models.load_model(MODEL_DIR, compile=False)

#     localizer = PatchLocalizer(
#         model=model,
#         patch_size=64,
#         stride=32
#     )

#     image_paths = list(Path(IMAGE_DIR).rglob("*.jpg"))

#     if not image_paths:
#         print("No images found.")
#         return

#     for img_path in image_paths:
#         print(f"Processing: {img_path}")

#         image_arr = load_image(img_path)
#         heatmap = localizer.localize(image_arr)

#         out_path = OUTPUT_DIR / f"{img_path.stem}.npy"
#         np.save(out_path, heatmap)

#     print("Patch localization artifacts generated.")

# if __name__ == "__main__":
#     main()


"""
Patch Localization Artifact Generator
=====================================

Offline script.
Uses TensorFlow.
Generates patch-level heatmaps as .npy files.

Output:
artifacts/patch/<artifact_hash>.npy
"""

import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

from patch_localization import PatchLocalizer
from common.artifact_utils import compute_artifact_hash

# -----------------------------
# CONFIG
# -----------------------------

MODEL_DIR = "model/1"
IMAGE_DIR = "images"
OUTPUT_DIR = Path("artifacts/patch")
IMG_SIZE = (128, 128)

PATCH_SIZE = 64
STRIDE = 32

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Utilities
# -----------------------------

def load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    return arr

# -----------------------------
# Main
# -----------------------------

def main():
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_DIR, compile=False)

    localizer = PatchLocalizer(
        model=model,
        patch_size=PATCH_SIZE,
        stride=STRIDE
    )

    for img_path in Path(IMAGE_DIR).rglob("*.jpg"):
        print(f"Processing: {img_path}")

        image_arr = load_image(img_path)
        patch_map = localizer.localize(image_arr)

        artifact_id = compute_artifact_hash(img_path)
        out_path = OUTPUT_DIR / f"{artifact_id}.npy"

        np.save(out_path, patch_map)
        print(f"Patch map saved → {out_path.name}")

    print("Patch localization artifacts generated.")

if __name__ == "__main__":
    main()