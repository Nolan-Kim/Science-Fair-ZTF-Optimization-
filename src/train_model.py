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

from features import build_feature_table


warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "new_data"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILES = {
    "CEPHEID": DATA_DIR / "cepheid.csv",
    "RR_LYRAE": DATA_DIR / "rr_lyrae.csv",
    "ECLIPSING_BINARY": DATA_DIR / "eclipsing_binary.csv",
    "MIRA": DATA_DIR / "mira.csv",
    "ELLIPSOIDAL": DATA_DIR / "ellipsoidal.csv",
    "ROTATIONAL": DATA_DIR / "rotational.csv"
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


def build_star_dataset(datasets):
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
            f"\nExcluding {len(ambiguous_ids):,} "
            "ambiguous source IDs"
        )

    all_stars = []

    for label, df in datasets.items():
        print(f"\nExtracting features for {label}")

        df = df[
            ~df["source_id"].isin(ambiguous_ids)
        ].copy()

        features = build_feature_table(df)

        if features.empty:
            print("No usable stars found.")
            continue

        features["g_n_observations"] = pd.to_numeric(
            features["g_n_observations"],
            errors="coerce"
        )

        features = features[
            features["g_n_observations"] >= MIN_G_OBSERVATIONS
        ].copy()

        features["variable_type"] = label

        all_stars.append(features)

        period_count = features["period_days"].notna().sum()
        quality_count = (features["period_quality"] == 1).sum()
        fourier_count = features["fourier_mean"].notna().sum()

        print(f"Usable stars: {len(features):,}")
        print(f"Stars with estimated periods: {period_count:,}")
        print(f"Stars passing period quality check: {quality_count:,}")
        print(f"Stars with Fourier features: {fourier_count:,}")

    if not all_stars:
        raise ValueError(
            "No usable stars found. Check your photometry files."
        )

    dataset = pd.concat(
        all_stars,
        ignore_index=True
    )

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan
    )

    dataset = dataset.drop_duplicates(
        subset=["source_id"],
        keep=False
    )

    if dataset.empty:
        raise ValueError(
            "No stars remain after feature extraction."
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

    missing_classes = set(DATA_FILES) - set(class_counts.index)

    if missing_classes or class_counts.min() < 2:
        raise ValueError(
            f"Every configured class needs at least two usable stars. "
            f"Missing classes: {sorted(missing_classes)}"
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
    probabilities = model.predict_proba(X_test)

    confidence = np.max(probabilities, axis=1)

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
            labels=model.classes_,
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
        "source_id": dataset.loc[X_test.index, "source_id"].values,
        "actual_class": y_test.values,
        "predicted_class": predictions,
        "confidence": confidence,
        "correct": y_test.values == predictions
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