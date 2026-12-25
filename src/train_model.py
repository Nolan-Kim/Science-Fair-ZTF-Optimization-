#NOTE: "data/variable_stars.csv" in features.py needs to include all data eventually. Rn we just have the rr lyrae data you pulled so we'll have to merge all the csvs into one big one for the model training code to work

import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


#config

DATA_PATH = "data/processed_features.csv"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "period_days",
    "mean_magnitude",
    "std_magnitude",
    "median_magnitude",
    "amplitude",
    "skewness",
    "kurtosis",
    "observation_count",
    "time_baseline",
    "phase_bin_std",
    "phase_bin_range"
]

MAIN_CLASSES = [
    "RR LYRAE",
    "ECLIPSING BINARY",
    "CEPHEID"
]

SUBTYPES = {
    "RR LYRAE": ["RRAB", "RRC", "RRD"],
    "ECLIPSING BINARY": ["EA", "EB", "EW"],
    "CEPHEID": ["DCEP", "ACEP", "BLHER", "CW", "RV"]
}


#training function
def train_random_forest(X, y, model_name):

    #separate training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    #initialize model
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    print(f"\nTraining {model_name}...")

    #train
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(f"\n{model_name} Results")

    print("Accuracy:", accuracy_score(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    #save model
    model_path = MODEL_DIR / f"{model_name}.pkl"
    joblib.dump(model, model_path)

    print(f"\nSaved model: {model_path}")

    return model

#load data

df = pd.read_csv(DATA_PATH)

print("Dataset loaded.")
print("Total stars:", len(df))

#main model classifier

main_data = df[
    df["variable_type"].isin(MAIN_CLASSES)
].copy()

X_main = main_data[FEATURE_COLUMNS]
y_main = main_data["variable_type"]

main_model = train_random_forest(
    X_main,
    y_main,
    "variable_type_rf"
)

#subtypes model

subtype_models = {}

for variable_class, allowed_subtypes in SUBTYPES.items():

    print(f"SUBTYPE CLASSIFIER: {variable_class}")

    #select stars belonging to this class
    class_data = df[
        (df["variable_type"] == variable_class) &
        (df["subtype"].isin(allowed_subtypes))
    ].copy()

    X = class_data[FEATURE_COLUMNS]
    y = class_data["subtype"]

    #check that enough examples exist
    if y.nunique() < 2:
        print("Not enough subtype classes to train this model")
        continue

    if y.value_counts().min() < 2:
        print("At least one subtype has fewer than two stars")
        continue

    model_name = variable_class.lower().replace(" ", "_") + "_subtype_rf"

    model = train_random_forest(
        X,
        y,
        model_name
    )

    subtype_models[variable_class] = model


print("All model training done")