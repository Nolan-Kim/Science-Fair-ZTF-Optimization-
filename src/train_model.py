from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "new_data"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILES = {
    "CEPHEID": DATA_DIR / "cepheid.csv",
    "RR_LYRAE": DATA_DIR / "rr_lyrae.csv",
    "ECLIPSING_BINARY": DATA_DIR / "eclipsing_binary.csv"
}

MIN_G_OBSERVATIONS = 5
TEST_SIZE = 0.20
RANDOM_STATE = 42

REQUIRED_COLUMNS = [
    "solution_id",
    "source_id",
    "transit_id",
    "g_n_obs",
    "g_obs_time",
    "g_flux",
    "g_flux_error",
    "g_flux_over_error",
    "g_mag",
    "bp_obs_time",
    "bp_flux",
    "bp_flux_error",
    "bp_flux_over_error",
    "bp_mag",
    "rp_obs_time",
    "rp_flux",
    "rp_flux_error",
    "rp_flux_over_error",
    "rp_mag",
    "transit_acq_flags",
    "transit_proc_flags",
    "phot_ccd_proc_flags",
    "xp_ccd_info_flags"
]

NUMERIC_COLUMNS = [
    "g_n_obs",
    "g_obs_time",
    "g_flux",
    "g_flux_error",
    "g_flux_over_error",
    "g_mag",
    "bp_obs_time",
    "bp_flux",
    "bp_flux_error",
    "bp_flux_over_error",
    "bp_mag",
    "rp_obs_time",
    "rp_flux",
    "rp_flux_error",
    "rp_flux_over_error",
    "rp_mag"
]


def load_data():
    datasets = {}

    for label, filepath in DATA_FILES.items():
        print(f"\nLoading {label}")

        if not filepath.exists():
            raise FileNotFoundError(f"Missing file: {filepath}")

        df = pd.read_csv(
            filepath,
            dtype={
                "source_id": "string",
                "solution_id": "string",
                "transit_id": "string"
            }
        )

        missing = [
            column for column in REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{filepath.name} is missing columns: {missing}"
            )

        df["source_id"] = df["source_id"].str.strip()

        for column in NUMERIC_COLUMNS:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=["source_id"])

        datasets[label] = df

        print(f"Observations: {len(df):,}")
        print(f"Unique stars: {df['source_id'].nunique():,}")

    return datasets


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
        "mean",
        "median",
        "std",
        "min",
        "max",
        "amplitude",
        "robust_amplitude",
        "skewness",
        "kurtosis",
        "observation_count",
        "time_baseline",
        "median_time_gap",
        "trend",
        "flux_mean",
        "flux_std",
        "flux_error_mean",
        "snr_mean"
    ]

    for suffix in suffixes:
        features[f"{band}_{suffix}"] = np.nan

    measurements = group[
        [time_column, magnitude_column]
    ].dropna()

    measurements = measurements.sort_values(time_column)

    if len(measurements) < 3:
        return features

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

    features[f"{band}_skewness"] = pd.Series(
        magnitude
    ).skew()

    features[f"{band}_kurtosis"] = pd.Series(
        magnitude
    ).kurtosis()

    features[f"{band}_observation_count"] = len(magnitude)
    features[f"{band}_time_baseline"] = np.ptp(time)

    if len(time) > 1:
        features[f"{band}_median_time_gap"] = np.median(
            np.diff(time)
        )

    if np.ptp(time) > 0:
        features[f"{band}_trend"] = np.polyfit(
            time - np.mean(time),
            magnitude,
            1
        )[0]

    for column, feature_name in [
        (flux_column, "flux"),
        (error_column, "flux_error"),
        (snr_column, "snr")
    ]:
        values = pd.to_numeric(
            group[column],
            errors="coerce"
        ).dropna()

        values = values[np.isfinite(values)]

        if len(values) > 0:
            if feature_name == "flux":
                features[f"{band}_flux_mean"] = values.mean()
                features[f"{band}_flux_std"] = values.std()

            elif feature_name == "flux_error":
                features[f"{band}_flux_error_mean"] = values.mean()

            elif feature_name == "snr":
                features[f"{band}_snr_mean"] = values.mean()

    return features


def extract_star_features(group):
    features = {}

    bands = [
        (
            "g",
            "g_obs_time",
            "g_mag",
            "g_flux",
            "g_flux_error",
            "g_flux_over_error"
        ),
        (
            "bp",
            "bp_obs_time",
            "bp_mag",
            "bp_flux",
            "bp_flux_error",
            "bp_flux_over_error"
        ),
        (
            "rp",
            "rp_obs_time",
            "rp_mag",
            "rp_flux",
            "rp_flux_error",
            "rp_flux_over_error"
        )
    ]

    for band, time, magnitude, flux, error, snr in bands:
        band_features = summarize_band(
            group,
            band,
            time,
            magnitude,
            flux,
            error,
            snr
        )

        if band == "g":
            if (
                pd.isna(band_features["g_observation_count"])
                or band_features["g_observation_count"]
                < MIN_G_OBSERVATIONS
            ):
                return None

        features.update(band_features)

    g_n_obs = group["g_n_obs"].dropna()

    if len(g_n_obs) > 0:
        features["g_n_obs_mean"] = g_n_obs.mean()
        features["g_n_obs_std"] = g_n_obs.std()

    return features


def build_star_dataset(datasets):
    all_stars = []
    class_source_ids = {}

    for label, df in datasets.items():
        class_source_ids[label] = set(
            df["source_id"].unique()
        )

    all_ids = {}

    for label, ids in class_source_ids.items():
        for source_id in ids:
            all_ids.setdefault(source_id, []).append(label)

    ambiguous_ids = {
        source_id
        for source_id, labels in all_ids.items()
        if len(labels) > 1
    }

    if ambiguous_ids:
        print(
            f"\nExcluding {len(ambiguous_ids)} "
            "ambiguous source IDs"
        )

    for label, df in datasets.items():
        print(f"\nExtracting features for {label}")

        df = df[
            ~df["source_id"].isin(ambiguous_ids)
        ]

        usable_stars = 0

        for source_id, group in df.groupby("source_id"):
            features = extract_star_features(group)

            if features is None:
                continue

            features["source_id"] = source_id
            features["variable_type"] = label

            all_stars.append(features)
            usable_stars += 1

        print(f"Usable stars: {usable_stars:,}")

    dataset = pd.DataFrame(all_stars)

    if dataset.empty:
        raise ValueError(
            "No usable stars found. Check your photometry files."
        )

    print("\nFinal class counts")
    print(dataset["variable_type"].value_counts())

    return dataset


def train_model(dataset):
    X = dataset.drop(
        columns=["source_id", "variable_type"]
    )

    y = dataset["variable_type"]

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")

    if X.empty:
        raise ValueError("No usable numerical features.")

    class_counts = y.value_counts()

    if len(class_counts) != 3 or class_counts.min() < 2:
        raise ValueError(
            "Each of the three classes needs at least "
            "two usable stars."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining Random Forest")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=500,
                max_depth=None,
                min_samples_split=4,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nRandom Forest results")
    print(f"Training stars: {len(X_train):,}")
    print(f"Testing stars: {len(X_test):,}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification report")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    labels = model.classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("Gaia DR4 Variable Star Classification")
    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    forest = model.named_steps["random_forest"]

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": forest.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        MODEL_DIR / "feature_importance.csv",
        index=False
    )

    print("\nTop 15 features")
    print(importance.head(15).to_string(index=False))

    plt.figure(figsize=(10, 7))

    top_features = importance.head(15).sort_values(
        "importance"
    )

    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )

    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Most Important Classification Features")
    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()

    results = pd.DataFrame({
        "source_id": dataset.loc[
            X_test.index, "source_id"
        ],
        "actual_class": y_test,
        "predicted_class": predictions
    })

    results.to_csv(
        MODEL_DIR / "test_predictions.csv",
        index=False
    )

    joblib.dump(
        {
            "pipeline": model,
            "feature_columns": list(X.columns),
            "classes": list(model.classes_)
        },
        MODEL_DIR / "gaia_random_forest.pkl"
    )

    print(f"\nModel and results saved in {MODEL_DIR}")


if __name__ == "__main__":
    print("Gaia DR4 variable star classification")

    datasets = load_data()

    star_dataset = build_star_dataset(datasets)

    star_dataset.to_csv(
        DATA_DIR / "star_features.csv",
        index=False
    )

    print("\nFeature dataset saved")

    train_model(star_dataset)

    print("\nTraining complete")