"""Shared API dependencies. Metadata reads do not deserialize a model."""
import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException
from pydantic import ValidationError

from api.schemas import ModelInfoResponse

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def get_experiments_dir() -> Path:
    """Resolve paths relative to the project, not the current directory."""
    return ROOT / "experiments"


def get_model_info(
    directory: Annotated[Path, Depends(get_experiments_dir)],
) -> ModelInfoResponse:
    """Read recorded evaluation metadata; never load or train the model."""
    try:
        info = json.loads((directory / "best_model_info.json").read_text(encoding="utf-8"))
        metrics = json.loads((directory / "final_test_metrics.json").read_text(encoding="utf-8"))
        labels = info["classes"]
        if labels != list(range(10)) or labels != metrics["labels"]:
            raise ValueError("Class labels do not match the digits contract")
        if info["test_samples"] != metrics["samples"]:
            raise ValueError("Test sample counts do not match")
        return ModelInfoResponse(
            model=info["selected_model"],
            features=info["features"],
            classes=len(labels),
            class_labels=labels,
            accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            cv_macro_f1=info["cv_macro_f1"],
            test_samples=metrics["samples"],
            model_loaded=False,
        )
    except (OSError, ValueError, TypeError, KeyError, ValidationError):
        logger.warning("Recorded model metadata unavailable or invalid")
        raise HTTPException(status_code=503, detail="Model metadata unavailable or invalid") from None
