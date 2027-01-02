import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    log_loss
)


PROJECT_DIR = Path(__file__).resolve().parent.parent

CLASSES = [
    "CEPHEID",
    "ECLIPSING_BINARY",
    "ELLIPSOIDAL",
    "MIRA",
    "ROTATIONAL",
    "RR_LYRAE"
]

PROBABILITY_COLUMNS = [
    f"probability_{name}" for name in CLASSES
]

REQUIRED_COLUMNS = [
    "source_id",
    "actual_class",
    "predicted_class",
    "confidence",
    "correct",
    *PROBABILITY_COLUMNS
]

N_BINS = 10


def calculate_ece(confidence, correct, bins=N_BINS):
    """Calculate top-label Expected Calibration Error."""

    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    bin_results = []

    for i in range(bins):
        lower = edges[i]
        upper = edges[i + 1]

        if i == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        mean_confidence = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        gap = abs(accuracy - mean_confidence)

        ece += (count / len(confidence)) * gap

        bin_results.append({
            "bin_lower": lower,
            "bin_upper": upper,
            "count": count,
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
            "calibration_gap": accuracy - mean_confidence
        })

    return ece, pd.DataFrame(bin_results)


def calculate_classwise_ece(probabilities, actual):
    """Calculate one-vs-rest ECE for each class."""

    results = []

    for i, class_name in enumerate(CLASSES):
        class_probability = probabilities[:, i]
        actual_class = (actual == class_name).astype(int)

        ece, _ = calculate_ece(
            class_probability,
            actual_class
        )

        results.append({
            "class": class_name,
            "average_probability": class_probability.mean(),
            "actual_frequency": actual_class.mean(),
            "ece": ece
        })

    return pd.DataFrame(results)


def calculate_high_confidence_errors(confidence, correct):
    results = []

    for threshold in [0.70, 0.80, 0.90, 0.95]:
        mask = confidence >= threshold
        count = int(mask.sum())

        if count == 0:
            results.append({
                "threshold": threshold,
                "predictions": 0,
                "accuracy": np.nan,
                "error_rate": np.nan
            })
            continue

        accuracy = correct[mask].mean()

        results.append({
            "threshold": threshold,
            "predictions": count,
            "accuracy": accuracy,
            "error_rate": 1 - accuracy
        })

    return pd.DataFrame(results)


def create_reliability_plot(bins, output_path):
    if bins.empty:
        return

    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.plot(
        bins["mean_confidence"],
        bins["accuracy"],
        marker="o",
        label="Model"
    )

    plt.xlabel("Average confidence")
    plt.ylabel("Actual accuracy")
    plt.title("Model Reliability Diagram")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def create_class_calibration_plot(class_results, output_path):
    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.scatter(
        class_results["average_probability"],
        class_results["actual_frequency"]
    )

    for _, row in class_results.iterrows():
        plt.annotate(
            row["class"],
            (row["average_probability"], row["actual_frequency"]),
            fontsize=8
        )

    plt.xlabel("Average predicted probability")
    plt.ylabel("Actual frequency")
    plt.title("Per-Class Calibration")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def evaluate(input_path, output_dir=None):

    input_path = Path(input_path).expanduser()

    if not input_path.is_absolute():
        candidates = [
            Path.cwd() / input_path,
            PROJECT_DIR / input_path
        ]

        input_path = next(
            (path for path in candidates if path.exists()),
            PROJECT_DIR / input_path
        )

    if not input_path.exists():
        raise FileNotFoundError(
            f"File not found: {input_path}"
        )

    if output_dir is None:
        output_dir = input_path.parent / "confidence_analysis"
    else:
        output_dir = Path(output_dir)

        if not output_dir.is_absolute():
            output_dir = PROJECT_DIR / output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        input_path,
        dtype={"source_id": "string"}
    )

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for column in ["confidence", *PROBABILITY_COLUMNS]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "actual_class",
            "predicted_class",
            "confidence",
            *PROBABILITY_COLUMNS
        ]
    ).copy()

    df["actual_class"] = df["actual_class"].str.strip().str.upper()
    df["predicted_class"] = (
        df["predicted_class"].str.strip().str.upper()
    )

    df = df[
        df["actual_class"].isin(CLASSES)
        & df["predicted_class"].isin(CLASSES)
    ].copy()

    if df.empty:
        raise ValueError("No valid labelled predictions found.")

    probabilities = df[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    confidence = df["confidence"].to_numpy(dtype=float)
    actual = df["actual_class"].to_numpy()
    predicted = df["predicted_class"].to_numpy()

    if not np.isfinite(probabilities).all():
        raise ValueError("Probability columns contain invalid values.")

    if not np.isfinite(confidence).all():
        raise ValueError("Confidence contains invalid values.")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
        or (confidence < 0).any()
        or (confidence > 1).any()
    ):
        raise ValueError("Probabilities and confidence must be between 0 and 1.")

    probability_sums = probabilities.sum(axis=1)

    if not np.allclose(probability_sums, 1.0, atol=1e-3):
        raise ValueError(
            "The six probability columns must sum to approximately 1 "
            "for every prediction."
        )

    calculated_confidence = probabilities.max(axis=1)

    if not np.allclose(
        confidence,
        calculated_confidence,
        atol=1e-3
    ):
        print(
            "WARNING: The confidence column does not consistently "
            "match the maximum class probability."
        )

    correct = (actual == predicted).astype(int)

    reported_correct = (
        df["correct"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
        .to_numpy()
    )

    if not np.array_equal(correct, reported_correct):
        print(
            "WARNING: The correct column disagrees with "
            "actual_class and predicted_class. Using the class labels."
        )

    accuracy = accuracy_score(actual, predicted)
    average_confidence = confidence.mean()
    confidence_gap = average_confidence - accuracy

    ece, reliability_bins = calculate_ece(
        confidence,
        correct
    )

    # Multiclass Brier score: sum of squared errors across six classes.
    one_hot = np.column_stack([
        (actual == class_name).astype(int)
        for class_name in CLASSES
    ])

    brier_score = np.mean(
        np.sum((probabilities - one_hot) ** 2, axis=1)
    )

    loss = log_loss(
        actual,
        probabilities,
        labels=CLASSES
    )

    classwise = calculate_classwise_ece(
        probabilities,
        actual
    )

    high_confidence = calculate_high_confidence_errors(
        confidence,
        correct
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=CLASSES,
            zero_division=0
        )
    )

    per_class = pd.DataFrame({
        "class": CLASSES,
        "precision": precision,
        "recall_class_accuracy": recall,
        "f1_score": f1,
        "support": support
    })

    per_class = per_class.merge(
        classwise,
        on="class"
    )

    print("\nConfidence Evaluation")
    print(f"Input: {input_path}")
    print(f"Predictions evaluated: {len(df):,}")

    print("\nOverall Metrics")
    print(f"Accuracy: {accuracy:.4f} ({accuracy:.2%})")
    print(
        f"Average confidence: {average_confidence:.4f} "
        f"({average_confidence:.2%})"
    )
    print(
        f"Confidence gap (confidence - accuracy): "
        f"{confidence_gap:+.4f} ({confidence_gap:+.2%})"
    )
    print(f"Expected Calibration Error: {ece:.4f}")
    print(f"Multiclass Brier score: {brier_score:.4f}")
    print(f"Log loss: {loss:.4f}")

    if confidence_gap < 0:
        print("Overall average indicates underconfidence.")
    elif confidence_gap > 0:
        print("Overall average indicates overconfidence.")
    else:
        print("Average confidence equals accuracy.")

    print("\nPer-Class Metrics")
    print(per_class.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nHigh-Confidence Predictions")
    print(
        high_confidence.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    reliability_bins.to_csv(
        output_dir / "reliability_bins.csv",
        index=False
    )

    per_class.to_csv(
        output_dir / "per_class_metrics.csv",
        index=False
    )

    high_confidence.to_csv(
        output_dir / "high_confidence_errors.csv",
        index=False
    )

    create_reliability_plot(
        reliability_bins,
        output_dir / "reliability_diagram.png"
    )

    create_class_calibration_plot(
        classwise,
        output_dir / "class_calibration.png"
    )

    print(f"\nAnalysis files saved to: {output_dir}")

    return {
        "accuracy": accuracy,
        "average_confidence": average_confidence,
        "confidence_gap": confidence_gap,
        "ece": ece,
        "brier_score": brier_score,
        "log_loss": loss
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate model confidence and calibration."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the prediction CSV."
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional folder for evaluation results."
    )

    args = parser.parse_args()

    evaluate(
        args.input,
        args.output_dir
    )