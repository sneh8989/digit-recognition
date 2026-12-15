"""Persist a fitted pipeline and verify integrity and predictions."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.utils.validation import check_is_fitted

LABELS = list(range(10))


def sha256_file(path):
    """Return a SHA-256 digest of the file bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def save_model(model, path):
    """Save a fitted estimator, including preprocessing, and return its hash."""
    check_is_fitted(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return sha256_file(path)


def load_model(path, expected_sha256):
    """Load only a trusted artifact after checking its expected digest."""
    if sha256_file(path) != expected_sha256:
        raise ValueError("Model SHA-256 mismatch")
    # Joblib uses pickle: never load an untrusted artifact, even with a hash.
    return joblib.load(path)


def verify_predictions(original, restored, X):
    """Require exact equality of predicted labels after a round trip."""
    if not np.array_equal(original.predict(X), restored.predict(X)):
        raise ValueError("Reloaded model predictions differ")
    return True


def evaluate_predictions(y_true, y_pred):
    """Compute final classification metrics with fixed digit labels."""
    correct = int(np.sum(np.asarray(y_true) == np.asarray(y_pred)))
    return {
        "samples": len(y_true), "correct": correct,
        "incorrect": len(y_true) - correct,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred,
            labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred,
            labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred,
            labels=LABELS, average="macro", zero_division=0)),
        "labels": LABELS,
        "confusion_matrix": confusion_matrix(y_true, y_pred,
            labels=LABELS).tolist(),
    }


def write_json(path, data):
    """Write readable, standards-compliant JSON metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_recorded_model(root):
    """Load your trusted local artifact only in the recorded environment."""
    root = Path(root)
    info = json.loads((root / "experiments/best_model_info.json").read_text(encoding="utf-8"))
    if info["python"] != platform.python_version():
        raise ValueError("Python version differs from metadata; use the training environment")
    for name, expected in info["dependencies"].items():
        if version(name) != expected:
            raise ValueError(f"{name} version differs from metadata; use the training environment")
    if info["artifact"] != "models/best_model.joblib":
        raise ValueError("Unexpected artifact path")
    path = root / info["artifact"]
    if path.stat().st_size != info["artifact_bytes"]:
        raise ValueError("Artifact size mismatch")
    return load_model(path, info["artifact_sha256"])
