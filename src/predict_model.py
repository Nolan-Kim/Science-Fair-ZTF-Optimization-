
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


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "new_data"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "gaia_random_forest.pkl"
DEFAULT_INPUT = DATA_DIR / "unclassified.csv"
OUTPUT_PATH = MODEL_DIR / "predictions.csv"

MIN_G_OBSERVATIONS = 5


def summarize_band(
    group,
    band,
    time_column,
    magnitude_column,
    flux_column,
    error_column,
    snr_column
):
    features = {}

    suffixes = [
        "mean", "median", "std", "min", "max",
        "amplitude", "robust_amplitude", "skewness",
        "kurtosis", "observation_count", "time_baseline",
        "median_time_gap", "trend", "flux_mean",
        "flux_std", "flux_error_mean", "snr_mean"
    ]

    for suffix in suffixes:
        features[f"{band}_{suffix}"] = np.nan

    measurements = group[
        [time_column, magnitude_column]
    ].dropna()

    measurements = measurements.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(measurements) < 3:
        return features

    measurements = measurements.sort_values(time_column)

    time = measurements[time_column].to_numpy(dtype=float)
    magnitude = measurements[magnitude_column].to_numpy(dtype=float)

    features[f"{band}_mean"] = np.mean(magnitude)
    features[f"{band}_median"] = np.median(magnitude)
    features[f"{band}_std"] = np.std(magnitude)
    features[f"{band}_min"] = np.min(magnitude)
    features[f"{band}_max"] = np.max(magnitude)
    features[f"{band}_amplitude"] = np.ptp(magnitude)

    features[f"{band}_robust_amplitude"] = (
        np.percentile(magnitude, 95)
        - np.percentile(magnitude, 5)
    )

    features[f"{band}_skewness"] = pd.Series(magnitude).skew()
    features[f"{band}_kurtosis"] = pd.Series(magnitude).kurtosis()
    features[f"{band}_observation_count"] = len(magnitude)
    features[f"{band}_time_baseline"] = np.ptp(time)

    if len(time) > 1:
        features[f"{band}_median_time_gap"] = np.median(
            np.diff(time)
        )

    if np.ptp(time) > 0:
        centered_time = time - np.mean(time)

        features[f"{band}_trend"] = np.polyfit(
            centered_time, magnitude, 1
        )[0]

    flux = pd.to_numeric(
        group[flux_column], errors="coerce"
    ).dropna()

    flux = flux[np.isfinite(flux)]

    if len(flux) > 0:
        features[f"{band}_flux_mean"] = flux.mean()
        features[f"{band}_flux_std"] = flux.std()

    errors = pd.to_numeric(
        group[error_column], errors="coerce"
    ).dropna()

    errors = errors[np.isfinite(errors)]

    if len(errors) > 0:
        features[f"{band}_flux_error_mean"] = errors.mean()

    snr = pd.to_numeric(
        group[snr_column], errors="coerce"
    ).dropna()

    snr = snr[np.isfinite(snr)]

    if len(snr) > 0:
        features[f"{band}_snr_mean"] = snr.mean()

    return features


def extract_star_features(group):
    features = {}

    bands = [
        (
            "g", "g_obs_time", "g_mag",
            "g_flux", "g_flux_error", "g_flux_over_error"
        ),
        (
            "bp", "bp_obs_time", "bp_mag",
            "bp_flux", "bp_flux_error", "bp_flux_over_error"
        ),
        (
            "rp", "rp_obs_time", "rp_mag",
            "rp_flux", "rp_flux_error", "rp_flux_over_error"
        )
    ]

    for band, time_col, mag_col, flux_col, error_col, snr_col in bands:
        band_features = summarize_band(
            group,
            band,
            time_col,
            mag_col,
            flux_col,
            error_col,
            snr_col
        )

        features.update(band_features)

    if (
        pd.isna(features["g_observation_count"])
        or features["g_observation_count"] < MIN_G_OBSERVATIONS
    ):
        return None

    g_n_obs = pd.to_numeric(
        group["g_n_obs"], errors="coerce"
    ).dropna()

    features["g_n_obs_mean"] = (
        g_n_obs.mean() if len(g_n_obs) else np.nan
    )

    features["g_n_obs_std"] = (
        g_n_obs.std() if len(g_n_obs) else np.nan
    )

    return features


def get_actual_class(group):
    """
    Retrieve the actual classification for one star.

    Returns None if variable_type is missing or empty.
    Raises an error if one star has conflicting labels.
    """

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
    """
    Compare predicted classifications against actual classifications.
    Only stars with known actual labels are included.
    """

    labeled = results.dropna(subset=["actual_class"]).copy()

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

    print("\n" + "=" * 55)
    print("MODEL EVALUATION")
    print("=" * 55)

    print(f"Stars evaluated: {len(labeled):,}")
    print(f"Correct predictions: {labeled['correct'].sum():,}")
    print(f"Incorrect predictions: {(~labeled['correct']).sum():,}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification report:")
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

    print("Confusion matrix:")
    print(matrix_df)

    print("\nPer-class accuracy:")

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

    print("Loading trained model...")

    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["pipeline"]
    feature_columns = saved_model["feature_columns"]

    # predict_proba columns follow model.classes_ order.
    classes = list(model.classes_)

    print("Loading Gaia DR4 observations...")

    df = pd.read_csv(input_path)

    required_columns = [
        "source_id",
        "g_obs_time", "g_mag", "g_flux",
        "g_flux_error", "g_flux_over_error", "g_n_obs",
        "bp_obs_time", "bp_mag", "bp_flux",
        "bp_flux_error", "bp_flux_over_error",
        "rp_obs_time", "rp_mag", "rp_flux",
        "rp_flux_error", "rp_flux_over_error"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["source_id"] = df["source_id"].astype("string")

    numeric_columns = [
        col for col in required_columns
        if col != "source_id"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)

    print(f"Observation rows: {len(df):,}")
    print(f"Unique stars: {df['source_id'].nunique():,}")

    has_labels = "variable_type" in df.columns

    if has_labels:
        print("Actual classifications found: yes")
    else:
        print("Actual classifications found: no")
        print("Predictions will not be evaluated.")

    star_features = []
    actual_classes = []
    skipped = 0

    for source_id, group in df.groupby("source_id"):

        features = extract_star_features(group)

        if features is None:
            skipped += 1
            continue

        features["source_id"] = source_id
        star_features.append(features)

        actual_classes.append(
            get_actual_class(group)
        )

    if not star_features:
        raise ValueError(
            "No stars had enough valid G-band observations."
        )

    feature_df = pd.DataFrame(star_features)

    X = feature_df.reindex(
        columns=feature_columns
    )

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    print(f"Stars ready for prediction: {len(X):,}")
    print(f"Stars skipped: {skipped:,}")

    print("\nClassifying stars...")

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    results = pd.DataFrame({
        "source_id": feature_df["source_id"].values,
        "actual_class": actual_classes,
        "predicted_class": predictions,
        "confidence": probabilities.max(axis=1)
    })

    results["correct"] = np.where(
        results["actual_class"].notna(),
        results["actual_class"] == results["predicted_class"],
        pd.NA
    )

    for i, class_name in enumerate(classes):
        results[f"probability_{class_name}"] = probabilities[:, i]

    results = results.sort_values(
        "confidence", ascending=False
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nPrediction counts:")
    print(results["predicted_class"].value_counts())

    evaluate_predictions(results, classes)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()