# Refactoring and validation report

## Changes

- Added one `main.py` entry point with an interactive menu and command-line options.
- Renamed source files and test modules to describe their responsibilities; moved individual workflows into the `scripts` package and documentation into `docs`.
- Updated imports and documentation; kept separate workflows accessible through the CLI or `python -m scripts.<module>`.
- Added read-only report verification, version-checked model loading, prepared-input inference and protection against accidental overwriting of the recorded experiment.
- Normalized `requirements.txt` from UTF-16 to UTF-8 without changing dependency pins. The existing documentation append helper was removed because its content was already included in the README.
- Excluded `.git`, `.venv` and caches from the distribution ZIP. Keep the original repository and virtual environment on your computer.

## Validation

- 48 automated tests passed (38 existing tests, 10 new CLI tests), 0 failures, in 17.57 seconds.
- Linux test environment: Python 3.13.5, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0, Joblib 1.5.3, pytest 9.0.2.
- Executed dataset exploration, Day 1 baseline/evaluation, preliminary comparison, five-fold CV and the full 49-configuration/245-fit tuning through the new entry point in a separate test copy. The expected SVM selection was reproduced.
- Strict verification and sample prediction passed on a compatible, previously generated Linux reference artifact; all 360 predictions and recorded metrics matched.
- The original Windows artifact was not deserialized in this Linux environment because its recorded dependency versions differ. The new read-only report check passed on the supplied original artifact and all reports. Run `python main.py --verify` and `python main.py --predict --sample-index 0` in the original Windows environment before submission.
- SHA-256 comparisons confirmed that the original model, all eight experiment reports, and all 13 intermediate output files are byte-for-byte unchanged. The original SVM artifact SHA-256 is `ee422d6145134360ecaaf476a970d3db91d1a6757e186d929598e7168bc50f89`.
- The original model's recorded test accuracy remains 97.50% (351/360). No model architecture or hyperparameters were intentionally changed.

## Final local check

From the updated project root, activate the original matching environment and run:

```powershell
python -m pip check
python main.py --results
python main.py --verify
python main.py --predict --sample-index 0
python -m pytest tests -v
git status
```

Use `python main.py --train --overwrite` only if you intentionally want to regenerate and replace the saved model and reports. The complete model bundle is kept in this archive; do not regenerate it merely to verify it. GitHub submission is a separate step.
