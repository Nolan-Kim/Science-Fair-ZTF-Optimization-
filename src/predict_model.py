from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from features import build_feature_table


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "new_data"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "gaia_random_forest.pkl"
DEFAULT_INPUT = DATA_DIR / "unclassified.csv"

OUTPUT_PATH = MODEL_DIR / "predictions.csv"
FEATURE_OUTPUT_PATH = DATA_DIR / "features.csv"


def get_actual_class(group):
    if "variable_type" not in group.columns:
        return None

    labels = (
        group["variable_type"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
    )

    labels = labels[labels != ""].unique()

    if len(labels) == 0:
        return None

    if len(labels) > 1:
        raise ValueError(
            f"Conflicting variable_type labels for source_id "
            f"{group['source_id'].iloc[0]}: {list(labels)}"
        )

    return labels[0]


def evaluate_predictions(results, classes):
    labeled = results.dropna(
        subset=["actual_class"]
    ).copy()

    if labeled.empty:
        print("\nNo actual classifications found.")
        print("Evaluation metrics were not calculated.")
        return

    unknown_labels = sorted(
        set(labeled["actual_class"]) - set(classes)
    )

    if unknown_labels:
        raise ValueError(
            "The input contains actual classifications not "
            f"present in the trained model: {unknown_labels}"
        )

    labeled["correct"] = (
        labeled["actual_class"] == labeled["predicted_class"]
    )

    accuracy = accuracy_score(
        labeled["actual_class"],
        labeled["predicted_class"]
    )

    print("\nModel evaluation")

    print(f"Stars evaluated: {len(labeled):,}")
    print(f"Correct predictions: {labeled['correct'].sum():,}")
    print(f"Incorrect predictions: {(~labeled['correct']).sum():,}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification report")

    print(
        classification_report(
            labeled["actual_class"],
            labeled["predicted_class"],
            labels=classes,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        labeled["actual_class"],
        labeled["predicted_class"],
        labels=classes
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {c}" for c in classes],
        columns=[f"Predicted {c}" for c in classes]
    )

    print("Confusion matrix")
    print(matrix_df)

    print("\nPer-class accuracy")

    for class_name in classes:
        class_rows = labeled[
            labeled["actual_class"] == class_name
        ]

        if len(class_rows) == 0:
            continue

        class_accuracy = class_rows["correct"].mean()

        print(
            f"{class_name}: {class_accuracy:.2%} "
            f"({class_rows['correct'].sum()}/{len(class_rows)})"
        )


def main():

    if len(sys.argv) > 2:
        raise ValueError(
            "Provide only one input CSV file."
        )

    input_path = (
        Path(sys.argv[1])
        if len(sys.argv) == 2
        else DEFAULT_INPUT
    )

    if not input_path.is_absolute():
        input_path = PROJECT_DIR / input_path

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    print("Loading trained model")

    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["pipeline"]
    feature_columns = saved_model["feature_columns"]

    classes = list(model.classes_)

    print("Loading Gaia DR4 observations")

    df = pd.read_csv(
        input_path,
        dtype={
            "source_id": "string",
            "solution_id": "string",
            "transit_id": "string"
        }
    )

    required_columns = [
        "source_id",
        "g_obs_time",
        "g_mag",
        "g_flux",
        "g_flux_error",
        "g_flux_over_error",
        "g_n_obs",
        "bp_obs_time",
        "bp_mag",
        "bp_flux",
        "bp_flux_error",
        "bp_flux_over_error",
        "rp_obs_time",
        "rp_mag",
        "rp_flux",
        "rp_flux_error",
        "rp_flux_over_error"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["source_id"] = (
        df["source_id"]
        .astype("string")
        .str.strip()
    )

    numeric_columns = [
        column for column in required_columns
        if column != "source_id"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=["source_id"]
    )

    print(f"Observation rows: {len(df):,}")
    print(f"Unique stars: {df['source_id'].nunique():,}")

    has_labels = "variable_type" in df.columns

    if has_labels:
        print("Actual classifications found: yes")
    else:
        print("Actual classifications found: no")
        print("Predictions will not be evaluated.")

    actual_classes = {}

    if has_labels:
        for source_id, group in df.groupby(
            "source_id",
            sort=False
        ):
            actual_classes[str(source_id).strip()] = (
                get_actual_class(group)
            )

    print("\nExtracting features")

    feature_df = build_feature_table(df)

    if feature_df.empty:
        raise ValueError(
            "No stars had enough valid observations."
        )

    feature_df["source_id"] = (
        feature_df["source_id"]
        .astype("string")
        .str.strip()
    )

    feature_df = feature_df[
        feature_df["g_n_observations"] >= 5
    ].copy()

    if feature_df.empty:
        raise ValueError(
            "No stars passed the minimum G-band observation requirement."
        )

    if has_labels:
        feature_df["variable_type"] = (
            feature_df["source_id"].map(actual_classes)
        )

    print(f"Stars ready for prediction: {len(feature_df):,}")

    feature_df.to_csv(
        FEATURE_OUTPUT_PATH,
        index=False
    )

    print(f"Features saved to: {FEATURE_OUTPUT_PATH}")

    X = feature_df.reindex(
        columns=feature_columns
    )

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    missing_feature_columns = [
        column for column in feature_columns
        if column not in feature_df.columns
    ]

    if missing_feature_columns:
        raise ValueError(
            "Generated features do not match the trained model. "
            f"Missing columns: {missing_feature_columns}"
        )

    print("\nClassifying stars")

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    results = pd.DataFrame({
        "source_id": feature_df["source_id"].values,
        "actual_class": (
            feature_df["variable_type"].values
            if has_labels
            else [None] * len(feature_df)
        ),
        "predicted_class": predictions,
        "confidence": probabilities.max(axis=1)
    })

    results["correct"] = pd.Series(
        [
            actual == predicted if pd.notna(actual) else pd.NA
            for actual, predicted in zip(
                results["actual_class"],
                results["predicted_class"]
            )
        ],
        dtype="boolean"
    )

    for index, class_name in enumerate(classes):
        results[f"probability_{class_name}"] = (
            probabilities[:, index]
        )

    results = results.sort_values(
        "confidence",
        ascending=False
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nPrediction counts")
    print(results["predicted_class"].value_counts())

    evaluate_predictions(
        results,
        classes
    )

    print(f"\nPredictions saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()