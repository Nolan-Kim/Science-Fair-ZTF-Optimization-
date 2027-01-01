from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "new_data" / "mira1k.csv"
OUTPUT_DIR = PROJECT_DIR / "new_data"

RANDOM_STATE = 42

TRAINING_STARS = 800
TESTING_STARS = 200


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"source_id": "string"}
    )

    if "source_id" not in df.columns:
        raise ValueError(
            "Input file is missing source_id."
        )

    df["source_id"] = (
        df["source_id"]
        .str.strip()
    )

    df = df.dropna(
        subset=["source_id"]
    )

    unique_ids = df["source_id"].unique()

    expected_stars = TRAINING_STARS + TESTING_STARS

    if len(unique_ids) != expected_stars:
        raise ValueError(
            f"Expected {expected_stars} unique stars, "
            f"but found {len(unique_ids)}."
        )

    print(f"Total observations: {len(df):,}")
    print(f"Total unique stars: {len(unique_ids):,}")

    shuffled_ids = pd.Series(unique_ids).sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    training_ids = set(
        shuffled_ids.iloc[:TRAINING_STARS]
    )

    testing_ids = set(
        shuffled_ids.iloc[TRAINING_STARS:]
    )

    training = df[
        df["source_id"].isin(training_ids)
    ].copy()

    testing = df[
        df["source_id"].isin(testing_ids)
    ].copy()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    training_path = OUTPUT_DIR / "mira.csv"
    testing_path = OUTPUT_DIR / "mira_test_set.csv"

    training.to_csv(
        training_path,
        index=False
    )

    testing.to_csv(
        testing_path,
        index=False
    )

    training_unique = training["source_id"].nunique()
    testing_unique = testing["source_id"].nunique()

    overlap = (
        set(training["source_id"])
        & set(testing["source_id"])
    )

    print("\nSplit results")

    print(
        f"Training: {training_unique} stars, "
        f"{len(training):,} observations"
    )

    print(
        f"Testing: {testing_unique} stars, "
        f"{len(testing):,} observations"
    )

    print(f"Overlapping stars: {len(overlap)}")

    print(f"\nSaved training file: {training_path}")
    print(f"Saved testing file: {testing_path}")

    if (
        training_unique != TRAINING_STARS
        or testing_unique != TESTING_STARS
        or len(overlap) != 0
    ):
        raise ValueError(
            "Split verification failed."
        )

    print("\nSplit completed successfully.")


if __name__ == "__main__":
    main()