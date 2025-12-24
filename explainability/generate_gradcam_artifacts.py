"""
Grad-CAM Artifact Generator
===========================

Offline script (runs locally with TensorFlow).
Generates Grad-CAM heatmaps and saves them as .npy files.

Output:
artifacts/gradcam/<image_name>.npy
"""

# import numpy as np
# import tensorflow as tf
# from pathlib import Path
# from PIL import Image

# # -----------------------------
# # CONFIG
# # -----------------------------

# MODEL_DIR = "models/keras_model"             # must contain saved_model.pb
# IMAGE_ROOT = "images"
# OUTPUT_DIR = Path("artifacts/gradcam")
# IMG_SIZE = (128, 128)

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # -----------------------------
# # Utilities
# # -----------------------------

# def load_image(path: Path):
#     img = Image.open(path).convert("RGB")
#     img = img.resize(IMG_SIZE)
#     arr = np.asarray(img, dtype="float32") / 255.0
#     return np.expand_dims(arr, axis=0)

# def find_last_conv_layer(model: tf.keras.Model):
#     for layer in reversed(model.layers):
#         if isinstance(layer, tf.keras.layers.Conv2D):
#             return layer.name
#     raise RuntimeError("No Conv2D layer found in model")

# # -----------------------------
# # Grad-CAM Core
# # -----------------------------

# def compute_gradcam(model, image_tensor, layer_name):
#     grad_model = tf.keras.models.Model(
#         inputs=model.inputs,
#         outputs=[model.get_layer(layer_name).output, model.output]
#     )

#     with tf.GradientTape() as tape:
#         conv_out, preds = grad_model(image_tensor)
#         class_idx = tf.argmax(preds[0])
#         loss = preds[:, class_idx]

#     grads = tape.gradient(loss, conv_out)
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

#     conv_out = conv_out[0]
#     heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)

#     heatmap = tf.maximum(heatmap, 0)
#     heatmap /= tf.reduce_max(heatmap) + 1e-8

#     return heatmap.numpy()

# # -----------------------------
# # Main
# # -----------------------------

# def main():
#     print("Loading model...")
#     model = tf.keras.models.load_model(MODEL_DIR, compile=False)

#     layer_name = find_last_conv_layer(model)
#     print(f"Using Grad-CAM layer: {layer_name}")

#     image_paths = list(Path(IMAGE_ROOT).rglob("*.jpg"))
#     if not image_paths:
#         raise RuntimeError("No images found under images/")

#     for img_path in image_paths:
#         print(f"Processing: {img_path}")
#         img_tensor = load_image(img_path)
#         heatmap = compute_gradcam(model, img_tensor, layer_name)

#         out_file = OUTPUT_DIR / f"{img_path.stem}.npy"
#         np.save(out_file, heatmap)

#     print("Grad-CAM artifact generation complete.")

# if __name__ == "__main__":
#     main()



import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

from common.artifact_utils import compute_artifact_hash

MODEL_DIR = "model/1"
IMAGE_DIR = "images"
OUTPUT_DIR = Path("artifacts/gradcam")
IMG_SIZE = (128, 128)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise RuntimeError("No Conv2D layer found")

def compute_gradcam(model, img_tensor, layer_name):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_tensor)
        loss = preds[:, tf.argmax(preds[0])]

    grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()

def main():
    model = tf.keras.models.load_model(MODEL_DIR, compile=False)
    layer = find_last_conv_layer(model)

    for img_path in Path(IMAGE_DIR).rglob("*.jpg"):
        img_tensor = load_image(img_path)
        heatmap = compute_gradcam(model, img_tensor, layer)

        artifact_id = compute_artifact_hash(img_path)
        out_path = OUTPUT_DIR / f"{artifact_id}.npy"
        np.save(out_path, heatmap)

        print(f"GradCAM saved → {out_path.name}")

if __name__ == "__main__":
    main()