<!-- AIML-002: DAY 2 -->
## Day 2 — Model experimentation and persistence (AIML-002)

Day 2 extends the Day 1 handwritten digit recognition proof of concept. The unified `main.py` dispatches Day 1 and Day 2 workflows; the original Day 1 runner lives in `scripts/run_baseline.py`. The development branch is `feature/aiml-002-model-experimentation`.

### Run the Day 2 workflow

From the repository root in the same activated environment used for training:

```powershell
python -m pip check
python main.py --compare       # preliminary training-side holdout
python main.py --cv       # 5-fold stratified CV
python main.py --tune       # full grid search, no final test evaluation
python main.py --train --overwrite       # reproduce all experiments, save and evaluate winner
python main.py --verify  # verify existing saved artifacts without fitting
python -m pytest tests -v
```

If the submitted artifacts already exist, run only the verifier and tests for a read-only check of the saved experiment (pytest may write caches). Task 5 overwrites the experiment reports and model if rerun; regenerate them together, not individually. Use the pinned dependencies in `requirements.txt` and the training versions in `experiments/best_model_info.json` when loading the submitted model. The recorded Windows environment is Python 3.14.4, scikit-learn 1.10.0 and pytest 9.2.0.

### Methodology

- `load_digits`: 1,797 images of 8 × 8 pixels, 64 features per sample, ten classes (0–9).
- Stratified 80:20 outer split, seed 42: 1,437 training and 360 test samples. Task 2 further splits the training data into 1,149 fit and 288 validation samples.
- Compare Logistic Regression, KNN, RBF SVM and Random Forest, with a separate majority-class dummy baseline. StandardScaler is inside the pipelines for the first three models; Random Forest uses raw features.
- Use identical five-fold stratified shuffled CV splits for each classifier, seed 42. Tune 49 configurations (245 CV fits plus four refits) on the outer training set only. Rank models by mean CV macro F1; break exact cross-model ties by lower F1 standard deviation then model name. Within-grid exact ties choose the first candidate.
- Select SVM (`C=1`, `gamma="scale"`, RBF kernel) before final testing. Save the complete fitted pipeline, check its SHA-256 and verify predictions after reloading.

### Actual Windows results (15 December 2026)

| Model | Default CV macro F1 | Best CV macro F1 | Tuned CV accuracy |
| --- | ---: | ---: | ---: |
| SVM | 98.12% | 98.12% | 98.12% |
| Random Forest | 97.27% | 97.69% | 97.70% |
| KNN | 97.56% | 97.62% | 97.63% |
| Logistic Regression | 96.79% | 96.79% | 96.80% |

Final test accuracy: **97.50%** (351/360); macro precision 97.60%, recall 97.48%, F1 97.48%. Day 1 Logistic Regression accuracy was 97.22% (350/360). This difference of one correct prediction is not proof of statistical superiority. All 38 tests passed on Windows in 11.95 s at the end of Task 5. The Task 6 submission verification and remote push are separate checks.

### Day 2 files

| Location | Purpose |
| --- | --- |
| `src/models.py` | Classifier factory and holdout comparison |
| `src/cross_validation.py` | Shared folds and CV statistics |
| `src/hyperparameter_tuning.py` | Parameter grids, search and model selection |
| `src/model_persistence.py` | Save/load, SHA-256 and metrics |
| `scripts/` (compare, cross-validation, tuning, experiment) | Experiment entry points |
| `scripts/verify_artifacts.py` | Read-only audit of generated reports and saved predictions |
| `tests/test_models.py`, `test_cross_validation.py`, `test_tuning.py`, `test_persistence.py` | Day 2 tests |
| `experiments/` | Eight CSV/JSON evidence files |
| `models/best_model.joblib` | Complete fitted pipeline |
| [experiment_report.md](experiment_report.md) | Experimental results and decision |
| [model_card.md](model_card.md) | Model usage, limitations and safety |
| [day2_report.md](day2_report.md) | Internship activity report |

### Inference without training

Run from the repository root. Only load the locally generated, trusted artifact with matching dependency versions. A matching checksum does not establish trust.

```python
import json
from pathlib import Path
from src.data_loader import load_data
from src.model_persistence import load_model

info = json.loads(Path("experiments/best_model_info.json").read_text(encoding="utf-8"))
model = load_model(info["artifact"], info["artifact_sha256"])
X = load_data().data[0:1]  # shape (1, 64)
print(model.predict(X))
```

This sample demonstrates inference, not independent evaluation. The project does not support arbitrary image uploads. The same outer test split was inspected on Day 1; CV winner scores may be optimistic because configurations share folds. External handwriting performance and production readiness are unverified.

### Artifact policy

For this small educational submission, track the eight experiment reports and the locally generated small model artifact (123,300 bytes in the recorded Windows run), subject to repository policy. Do not commit `.venv`, caches or temporary `outputs/` files. In larger projects use approved artifact storage and a model registry. Treat the model and metadata as a matched pair; never load an untrusted serialized file. Timing, timestamps and artifact bytes may differ across platforms and reruns.
