# """
# Studio Inference Orchestrator
# =============================

# Runs in SageMaker Studio / local research environment.

# Responsibilities:
# - Load input image
# - Apply ELA preprocessing
# - Invoke SageMaker CNN endpoint
# - Run OCR (optional)
# - Run explainability modules (optional)
# - Fuse all signals into a final decision

# This file MUST NOT require TensorFlow.
# """

# import sys
# import json
# import boto3
# import numpy as np
# from pathlib import Path
# from PIL import Image, ImageChops, ImageEnhance

# try:
#     from ocr import OCRExtractor
#     OCR_AVAILABLE = True
# except Exception:
#     OCR_AVAILABLE = False

# # -----------------------------
# # Configuration
# # -----------------------------

# AWS_REGION = "ca-central-1"
# ENDPOINT_NAME = "tampering-detection-20251221175037"

# # CNN thresholds
# CNN_LOW = 0.30
# CNN_MED = 0.40
# CNN_HIGH = 0.60

# # OCR heuristic
# OCR_DENSE = 200

# # -----------------------------
# # Normalization Weights
# # -----------------------------

# W_CNN = 0.55
# W_OCR = 0.20
# W_GRADCAM = 0.15
# W_UNCERTAINTY = 0.10
# W_PATCH = 0.10

# OCR_DENSE = 200          # empirical threshold
# UNCERTAINTY_HIGH = 0.15
# GRADCAM_ACTIVE = 0.25    # % area activated

# # -----------------------------
# # Optional Modules (Safe Import)
# # -----------------------------

# def safe_import(module_name):
#     try:
#         return __import__(module_name)
#     except Exception:
#         return None

# ocr_module = safe_import("ocr")
# fusion_module = safe_import("fusion")
# gradcam_module = safe_import("grad_cam")
# mc_module = safe_import("mc_dropout")
# patch_module = safe_import("patch_localization")

# # -----------------------------
# # AWS Runtime Client
# # -----------------------------

# sagemaker_runtime = boto3.client(
#     "sagemaker-runtime",
#     region_name=AWS_REGION
# )

# # -----------------------------
# # ELA Preprocessing
# # -----------------------------

# def convert_to_ela_image(image_path, quality=90):
#     original = Image.open(image_path).convert("RGB")
#     temp_path = "/tmp/temp.jpg"
#     original.save(temp_path, "JPEG", quality=quality)

#     compressed = Image.open(temp_path)
#     ela_image = ImageChops.difference(original, compressed)

#     extrema = ela_image.getextrema()
#     max_diff = max([ex[1] for ex in extrema])
#     scale = 255.0 / max_diff if max_diff != 0 else 1

#     ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
#     return ela_image

# def preprocess_image(image_path, size=(128, 128)):
#     ela_img = convert_to_ela_image(image_path)
#     ela_img = ela_img.resize(size)
#     arr = np.array(ela_img).astype("float32") / 255.0
#     arr = np.expand_dims(arr, axis=0)
#     return arr

# # -----------------------------
# # CNN Inference (SageMaker)
# # -----------------------------

# def run_cnn_inference(image_tensor):
#     payload = json.dumps({"instances": image_tensor.tolist()})

#     response = sagemaker_runtime.invoke_endpoint(
#         EndpointName=ENDPOINT_NAME,
#         ContentType="application/json",
#         Body=payload
#     )

#     result = json.loads(response["Body"].read().decode())
#     tampered_prob = float(result["predictions"][0][1])
#     return tampered_prob

# # -----------------------------
# # OCR 
# # -----------------------------

# def run_ocr(image_path):
#     if not OCR_AVAILABLE:
#         return []

#     try:
#         extractor = OCRExtractor()
#         results = extractor.extract(image_path)
#         return results
#     except Exception:
#         return []


# # -----------------------------
# # Explainability (Optional)
# # -----------------------------

# def load_gradcam(image_path):
#     gradcam_path = Path("artifacts/gradcam") / (Path(image_path).stem + ".npy")

#     if not gradcam_path.exists():
#         return None

#     heatmap = np.load(gradcam_path)

#     if heatmap.ndim != 2:
#         return None

#     return heatmap

# def load_patch_map(image_path):
#     path = Path("artifacts/patch") / (Path(image_path).stem + ".npy")
#     if not path.exists():
#         return None
#     return np.load(path)

# def load_uncertainty(image_path):
#     path = Path("artifacts/uncertainty") / (Path(image_path).stem + ".json")

#     if not path.exists():
#         return None

#     with open(path) as f:
#         return json.load(f)

# def load_uncertainty(image_path):
#     artifact_id = compute_artifact_hash(image_path)
#     path = Path("artifacts/uncertainty") / f"{artifact_id}.json"
#     if not path.exists():
#         return None
#     with open(path) as f:
#         return json.load(f)
        
# def run_patch_localization(image_tensor):
#     if patch_module is None:
#         return None

#     try:
#         return patch_module.localize(image_tensor)
#     except Exception:
#         return None

# def run_mc_dropout(image_tensor):
#     if mc_module is None:
#         return None

#     try:
#         return mc_module.estimate_uncertainty(image_tensor)
#     except Exception:
#         return None
        
# def normalize_ocr(tokens):
#     return min(tokens / OCR_DENSE, 1.0)

# def normalize_uncertainty(uncertainty):
#     if uncertainty is None:
#         return 0.0

#     std = uncertainty.get("std", 0.0)
#     return min(std / UNCERTAINTY_HIGH, 1.0)

# def normalize_gradcam(gradcam_map):
#     if gradcam_map is None:
#         return 0.0

#     active_ratio = np.mean(gradcam_map > 0.5)
#     return min(active_ratio / GRADCAM_ACTIVE, 1.0)

# def normalize_patch(patch_map):
#     if patch_map is None:
#         return 0.0
#     return float(np.mean(patch_map))
    
# # -----------------------------
# # Fusion
# # -----------------------------

# def fuse_scores(cnn_score, ocr_tokens, gradcam_map=None, patch_map=None, uncertainty=None):
#     explanations = []

#     cnn_norm = cnn_score
#     ocr_norm = normalize_ocr(ocr_tokens)
#     gradcam_norm = normalize_gradcam(gradcam_map)
#     patch_norm = normalize_patch(patch_map)
#     uncertainty_norm = normalize_uncertainty(uncertainty)

#     final_score = (
#         W_CNN * cnn_norm +
#         W_OCR * ocr_norm +
#         W_GRADCAM * gradcam_norm +
#         W_PATCH * patch_norm +
#         W_UNCERTAINTY * uncertainty_norm
#     )

#     # ---- Explanations ----
#     if cnn_norm > 0.6:
#         explanations.append("High visual tampering likelihood")

#     if ocr_norm > 0.7:
#         explanations.append("Unusually dense OCR content")

#     if gradcam_norm > 0.5:
#         explanations.append("Tampering localized to specific regions")

#     if patch_norm > 0.5:
#         explanations.append("Patch-level tampering detected")

#     if uncertainty_norm > 0.7:
#         explanations.append("Model prediction unstable under perturbation")

#     # ---- Risk Tier ----
#     if final_score < 0.4:
#         tier = "LOW"
#     elif final_score < 0.7:
#         tier = "MEDIUM"
#     else:
#         tier = "HIGH"

#     return {
#         "cnn_score": round(cnn_norm, 3),
#         "ocr_score": round(ocr_norm, 3),
#         "gradcam_score": round(gradcam_norm, 3),
#         "patch_score": round(patch_norm, 3),
#         "uncertainty_score": round(uncertainty_norm, 3),
#         "final_risk_score": round(final_score, 3),
#         "risk_tier": tier,
#         "explanations": explanations
#     }



# # -----------------------------
# # Risk Classification
# # -----------------------------

# def classify_risk(score):
#     if score < CNN_LOW:
#         return "LOW"
#     elif score < CNN_HIGH:
#         return "MEDIUM"
#     return "HIGH"


# # -----------------------------
# # Main Entry
# # -----------------------------

# def main():
#     image_path = sys.argv[1]
#     print(f"Loading image: {image_path}")

#     x = preprocess_image(image_path)
#     cnn_score = run_cnn_inference(x)

#     print("CNN tampered probability:", cnn_score)
#     print("Running OCR...")

#     ocr_results = run_ocr(image_path)

#     gradcam_map = load_gradcam(image_path)

#     patch_map = load_patch_map(image_path)

#     uncertainty = load_uncertainty(image_path)

#     result = fuse_scores(
#         cnn_score,
#         len(ocr_results),
#         gradcam_map,
#         patch_map,
#         uncertainty
#     )

#     print("\n===== FINAL DECISION =====")
#     print(json.dumps(result, indent=2))



# # -----------------------------
# # Bootstrap
# # -----------------------------

# if __name__ == "__main__":
#     main()





"""
Studio Inference Orchestrator
=============================

Runs in SageMaker Studio / local research environment.

This file MUST NOT require TensorFlow.
"""

import os
import tempfile
import sys
import json
import boto3
import numpy as np
from pathlib import Path
from PIL import Image, ImageChops, ImageEnhance

from common.artifact_utils import compute_artifact_hash

try:
    from ocr import OCRExtractor
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# -----------------------------
# Configuration
# -----------------------------

AWS_REGION = "ca-central-1"
ENDPOINT_NAME = "tampering-detection-20251221175037"

CNN_LOW = 0.30
CNN_HIGH = 0.60
OCR_DENSE = 200

W_CNN = 0.55
W_OCR = 0.20
W_GRADCAM = 0.15
W_PATCH = 0.10
W_UNCERTAINTY = 0.10

UNCERTAINTY_HIGH = 0.15
GRADCAM_ACTIVE = 0.25

# -----------------------------
# AWS Runtime Client
# -----------------------------

sagemaker_runtime = boto3.client(
    "sagemaker-runtime",
    region_name=AWS_REGION
)

# -----------------------------
# ELA Preprocessing
# -----------------------------

def convert_to_ela_image(image_path, quality=90):
    original = Image.open(image_path).convert("RGB")
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, "temp.jpg")
    original.save(temp_path, "JPEG", quality=quality)
    compressed = Image.open(temp_path)

    ela_image = ImageChops.difference(original, compressed)
    max_diff = max([ex[1] for ex in ela_image.getextrema()])
    scale = 255.0 / max_diff if max_diff else 1
    return ImageEnhance.Brightness(ela_image).enhance(scale)

def preprocess_image(image_path, size=(128, 128)):
    ela = convert_to_ela_image(image_path).resize(size)
    arr = np.array(ela).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

# -----------------------------
# CNN Inference
# -----------------------------

def run_cnn_inference(image_tensor):
    payload = json.dumps({"instances": image_tensor.tolist()})
    response = sagemaker_runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Body=payload
    )
    result = json.loads(response["Body"].read())
    return float(result["predictions"][0][1])

# -----------------------------
# OCR
# -----------------------------

def run_ocr(image_path):
    if not OCR_AVAILABLE:
        return []
    try:
        return OCRExtractor().extract(image_path)
    except Exception:
        return []

# -----------------------------
# Artifact Loaders
# -----------------------------

def load_artifact(folder, image_path, suffix):
    artifact_id = compute_artifact_hash(Path(image_path))
    path = Path("artifacts") / folder / f"{artifact_id}.{suffix}"
    if not path.exists():
        return None
    return np.load(path) if suffix == "npy" else json.loads(path.read_text())

def load_gradcam(image_path):
    return load_artifact("gradcam", image_path, "npy")

def load_patch(image_path):
    return load_artifact("patch", image_path, "npy")

def load_uncertainty(image_path):
    return load_artifact("uncertainty", image_path, "json")

# -----------------------------
# Normalization
# -----------------------------

def normalize_ocr(tokens):
    return min(tokens / OCR_DENSE, 1.0)

def normalize_gradcam(hm):
    if hm is None:
        return 0.0
    return min(np.mean(hm > 0.5) / GRADCAM_ACTIVE, 1.0)

def normalize_patch(pm):
    return float(np.mean(pm)) if pm is not None else 0.0

def normalize_uncertainty(u):
    if not u:
        return 0.0
    return min(u.get("std", 0.0) / UNCERTAINTY_HIGH, 1.0)

# -----------------------------
# Fusion
# -----------------------------

def fuse_scores(cnn, ocr_tokens, gradcam, patch, uncertainty):
    explanations = []

    scores = {
        "cnn": cnn,
        "ocr": normalize_ocr(ocr_tokens),
        "gradcam": normalize_gradcam(gradcam),
        "patch": normalize_patch(patch),
        "uncertainty": normalize_uncertainty(uncertainty),
    }

    final = (
        W_CNN * scores["cnn"] +
        W_OCR * scores["ocr"] +
        W_GRADCAM * scores["gradcam"] +
        W_PATCH * scores["patch"] +
        W_UNCERTAINTY * scores["uncertainty"]
    )

    if scores["ocr"] > 0.7:
        explanations.append("Unusually dense OCR content")
    if scores["gradcam"] > 0.5:
        explanations.append("Tampering localized to specific regions")
    if scores["patch"] > 0.5:
        explanations.append("Patch-level tampering detected")

    tier = "LOW" if final < 0.4 else "MEDIUM" if final < 0.7 else "HIGH"

    return {
        **{f"{k}_score": round(v, 3) for k, v in scores.items()},
        "final_risk_score": round(final, 3),
        "risk_tier": tier,
        "explanations": explanations
    }

# -----------------------------
# Main
# -----------------------------

def main():
    image_path = sys.argv[1]
    print(f"Loading image: {image_path}")

    x = preprocess_image(image_path)
    cnn_score = run_cnn_inference(x)

    result = fuse_scores(
        cnn_score,
        len(run_ocr(image_path)),
        load_gradcam(image_path),
        load_patch(image_path),
        load_uncertainty(image_path)
    )

    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
