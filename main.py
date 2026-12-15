"""Unified terminal entry point for the digit recognition project."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

COMMANDS = (
    ("baseline", "Run Day 1 baseline and evaluation"),
    ("explore", "Explore the digits dataset"),
    ("compare", "Compare four classifiers"),
    ("cv", "Run five-fold cross-validation"),
    ("tune", "Perform hyperparameter tuning"),
    ("train", "Reproduce the complete experiment and save the winner"),
    ("predict", "Predict a digit using the saved model"),
    ("verify", "Verify saved model and experiment reports"),
    ("results", "View recorded experiment results"),
    ("reports_only", "Check reports and checksum without loading the model"),
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for name, description in COMMANDS:
        group.add_argument("--" + name.replace("_", "-"), dest="action",
                           action="store_const", const=name, help=description)
    parser.add_argument("--sample-index", type=int, default=None,
                        help="Dataset sample index for --predict (default 0)")
    parser.add_argument("--pixels", type=float, nargs=64,
                        help="64 row-major grayscale values (0–16) for --predict")
    parser.add_argument("--no-show", action="store_true", help="Save exploration plot without displaying it")
    parser.add_argument("--overwrite", action="store_true",
                        help="Explicitly allow --train to replace the existing artifact and reports")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.sample_index is not None or args.pixels is not None) and args.action != "predict":
        parser.error("--sample-index and --pixels require --predict")
    if args.sample_index is not None and args.pixels is not None:
        parser.error("Choose either --sample-index or --pixels, not both")
    if args.overwrite and args.action != "train":
        parser.error("--overwrite requires --train")
    if args.no_show and args.action != "explore":
        parser.error("--no-show requires --explore")
    return args


def predict_digit(root, sample_index=None, pixels=None):
    """Predict on a dataset example or already prepared 8x8 input."""
    import numpy as np
    from src.data_loader import load_data
    from src.model_persistence import load_recorded_model

    if pixels is not None:
        X = np.asarray(pixels, dtype=float)
        if X.shape != (64,) or not np.isfinite(X).all() or (X < 0).any() or (X > 16).any():
            raise ValueError("Provide exactly 64 finite pixel values in the range 0–16")
        X = X.reshape(1, 64)
        actual = None
    else:
        digits = load_data()
        index = 0 if sample_index is None else sample_index
        if not 0 <= index < len(digits.target):
            raise ValueError(f"Sample index must be between 0 and {len(digits.target)-1}")
        X = digits.data[index:index+1]
        actual = int(digits.target[index])
    model = load_recorded_model(root)
    prediction = int(model.predict(X)[0])
    if actual is not None:
        print("Actual:", actual)
    print("Predicted:", prediction)
    return prediction


def has_artifacts(root):
    return (root / "models/best_model.joblib").exists() or any((root / "experiments").glob("*"))


def dispatch(args, root=ROOT):
    root = Path(root)
    action = args.action
    if action == "baseline":
        from scripts.run_baseline import main as run
        run()
    elif action == "explore":
        from src.data_loader import load_data, explore_data, visualize_data
        digits = load_data()
        explore_data(digits)
        visualize_data(digits, show=not args.no_show)
    elif action == "compare":
        from scripts.compare_models import main as run
        run()
    elif action == "cv":
        from scripts.run_cross_validation import main as run
        run()
    elif action == "tune":
        from scripts.tune_models import main as run
        run()
    elif action == "train":
        if has_artifacts(root) and not args.overwrite:
            raise ValueError("Existing experiment artifacts found; back them up and use --train --overwrite to replace them")
        from scripts.run_experiment import main as run
        run()
    elif action == "predict":
        predict_digit(root, args.sample_index, args.pixels)
    elif action in {"verify", "reports_only"}:
        from scripts.verify_artifacts import verify
        verify(root, reports_only=action == "reports_only")
    elif action == "results":
        info = json.loads((root / "experiments/best_model_info.json").read_text(encoding="utf-8"))
        metrics = json.loads((root / "experiments/final_test_metrics.json").read_text(encoding="utf-8"))
        print("Recorded model:", info["selected_model"])
        print(f"CV macro F1: {info['cv_macro_f1']:.4f}")
        print(f"Test accuracy: {metrics['accuracy']:.4f}")
        print(f"Test macro F1: {metrics['macro_f1']:.4f}")
        print(f"Correct: {metrics['correct']} / {metrics['samples']}")
        print("Recorded results only; run --verify to verify the model.")
    else:
        raise ValueError(f"Unknown action: {action}")


def menu():
    while True:
        print("\nHANDWRITTEN DIGIT RECOGNITION | AIML-001 & AIML-002")
        for i, (_, description) in enumerate(COMMANDS, 1):
            print(f"{i:2}. {description}")
        print(" 0. Exit")
        try:
            choice = input("Select an option: ").strip()
            if choice == "0":
                return 0
            if not choice.isdecimal() or not 1 <= int(choice) <= len(COMMANDS):
                print("Invalid choice. Try again.")
                continue
            action = COMMANDS[int(choice)-1][0]
            args = argparse.Namespace(action=action, sample_index=None, pixels=None,
                                      no_show=False, overwrite=False)
            if action == "train" and has_artifacts(ROOT):
                if input("This replaces the saved model and reports. Type YES to continue: ") != "YES":
                    print("Cancelled; existing artifacts unchanged.")
                    continue
                args.overwrite = True
            if action == "predict":
                sample = input("Dataset sample index (0–1796, Enter for 0): ").strip()
                args.sample_index = int(sample) if sample else 0
            try:
                dispatch(args)
            except (ValueError, OSError) as exc:
                print(f"Error: {exc}")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0
        except ValueError as exc:
            print(f"Error: {exc}")


def main(argv=None):
    args = parse_args(argv)
    if args.action is None:
        return menu()
    try:
        dispatch(args)
    except (ValueError, OSError) as exc:
        import sys
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
