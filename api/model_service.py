"""Load a trusted local artifact once and serve predictions without fitting."""
from dataclasses import dataclass
from pathlib import Path
import json
from numbers import Integral

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from api.schemas import ModelInfoResponse
from src.model_persistence import load_recorded_model

REQUIRED_VERSIONS = {"scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl"}
CLASSIFIERS = {"svm": "SVC", "knn": "KNeighborsClassifier",
               "logistic_regression": "LogisticRegression",
               "random_forest": "RandomForestClassifier"}


def read_model_info(directory: Path) -> ModelInfoResponse:
    """Read and validate the recorded evaluation reports, without deserializing."""
    info = json.loads((directory / "best_model_info.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "final_test_metrics.json").read_text(encoding="utf-8"))
    labels = info["classes"]
    if labels != list(range(10)) or labels != metrics["labels"]:
        raise ValueError("Class labels do not match the digits contract")
    if info["test_samples"] != metrics["samples"]:
        raise ValueError("Test sample counts do not match")
    return ModelInfoResponse(
        model=info["selected_model"], features=info["features"], classes=len(labels),
        class_labels=labels, accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"],
        cv_macro_f1=info["cv_macro_f1"], test_samples=metrics["samples"], model_loaded=False,
    )


@dataclass(frozen=True)
class ModelService:
    model: object
    info: ModelInfoResponse

    @classmethod
    def load(cls, root: Path) -> "ModelService":
        directory = root / "experiments"
        info = read_model_info(directory)
        recorded = json.loads((directory / "best_model_info.json").read_text(encoding="utf-8"))
        if not REQUIRED_VERSIONS.issubset(recorded["dependencies"]):
            raise ValueError("Missing training dependency versions")
        # Existing Day 2 loader checks Python/dependency versions, fixed artifact
        # path, byte size and SHA-256 before calling joblib.load.
        model = load_recorded_model(root)
        check_is_fitted(model)
        if model.n_features_in_ != 64 or list(model.classes_) != list(range(10)):
            raise ValueError("Fitted model does not match the digits contract")
        if info.model == "random_forest":
            classifier = model
        else:
            if not isinstance(model, Pipeline) or not isinstance(model.named_steps.get("scaler"), StandardScaler):
                raise ValueError("Expected fitted preprocessing pipeline")
            classifier = model.named_steps["classifier"]
        if type(classifier).__name__ != CLASSIFIERS.get(info.model):
            raise ValueError("Fitted classifier does not match recorded model")
        return cls(model=model, info=info.model_copy(update={"model_loaded": True}))

    def predict(self, pixels: list[float]) -> int:
        """Pass one validated 8x8 sample through the original fitted pipeline."""
        values = np.asarray(pixels, dtype=np.float64)
        if values.shape != (64,) or not np.isfinite(values).all() or (values < 0).any() or (values > 16).any():
            raise ValueError("Expected 64 finite pixels in range 0–16")
        result = self.model.predict(values.reshape(1, 64))
        if np.shape(result) != (1,) or not isinstance(result[0], Integral) or not 0 <= result[0] <= 9:
            raise ValueError("Unexpected classifier output")
        return int(result[0])
