# common/artifact_utils.py

import hashlib
from pathlib import Path

def compute_artifact_hash(image_path: Path, model_version="cnn_v1.0"):
    h = hashlib.sha256()
    h.update(image_path.read_bytes())
    h.update(model_version.encode())
    return h.hexdigest()[:16]