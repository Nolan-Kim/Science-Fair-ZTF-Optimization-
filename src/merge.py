from pathlib import Path
from datetime import datetime
import argparse

import pandas as pd
"""
NOTE: python src/merge.py `
    --cepheid new_data/cepheid.csv `
    --rr-lyrae new_data/rr_lyrae.csv `
    --eclipsing-binary new_data/eclipsing_binary.csv `
    --mira new_data/mira.csv `
    --ellipsoidal new_data/ellipsoidal.csv `
    --rotational new_data/rotational.csv
"""

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "new_data"


def resolve_path(path):
    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_DIR / path

    return path


def merge_csvs(input_files):

    print("\nGaia DR4 CSV merger")

    datasets = []
    reference_columns = None

    for file_path, star_type in input_files:

        file_path = resolve_path(file_path)
        star_type = star_type.upper()

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing input file: {file_path}"
            )

        print(f"\nLoading: {file_path.name}")
        print(f"Classification: {star_type}")

        df = pd.read_csv(
            file_path,
            dtype={"source_id": "string"}
        )

        if "source_id" not in df.columns:
            raise ValueError(
                f"Missing source_id column in {file_path.name}"
            )

        if df["source_id"].isna().any():
            raise ValueError(
                f"Missing source_id values in {file_path.name}"
            )

        original_columns = [
            col for col in df.columns
            if col != "variable_type"
        ]

        if reference_columns is None:
            reference_columns = original_columns

        elif original_columns != reference_columns:
            raise ValueError(
                f"Column mismatch in {file_path.name}.\n"
                "All input files must have identical original "
                "columns in identical order."
            )

        print(f"Observations: {len(df):,}")
        print(f"Unique stars: {df['source_id'].nunique():,}")

        df = df.drop(columns=["variable_type"], errors="ignore")
        df["variable_type"] = star_type

        datasets.append(df)

    print("\nMerging datasets...")

    merged_df = pd.concat(
        datasets,
        ignore_index=True
    )

    classes_per_star = (
        merged_df.groupby("source_id")["variable_type"].nunique()
    )

    conflicting_stars = classes_per_star[
        classes_per_star > 1
    ]

    if len(conflicting_stars) > 0:
        raise ValueError(
            f"\n{len(conflicting_stars)} source_id values appear "
            "in multiple classification files.\n"
            "Resolve these conflicts before merging."
            f"includes stars {conflicting_stars}"
        )

    if "transit_id" in merged_df.columns:

        duplicate_count = merged_df.duplicated(
            subset=["source_id", "transit_id"]
        ).sum()

        if duplicate_count > 0:
            print(
                f"\nWARNING: {duplicate_count:,} duplicate "
                "source_id/transit_id combinations detected."
            )
            print(
                "These rows are preserved. Check whether "
                "the source files overlap."
            )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = DATA_DIR / f"gaia_merged_{timestamp}.csv"

    counter = 1

    while output_path.exists():
        output_path = (
            DATA_DIR /
            f"gaia_merged_{timestamp}_{counter}.csv"
        )
        counter += 1

    merged_df.to_csv(
        output_path,
        index=False
    )

    print("\nMerging complete")

    print(f"Total observations: {len(merged_df):,}")
    print(
        f"Total unique stars: "
        f"{merged_df['source_id'].nunique():,}"
    )

    print("\nStars by classification:")

    for star_type, count in (
        merged_df.groupby("variable_type")["source_id"].nunique().items()
    ):
        print(f"{star_type}: {count:,}")

    print("\nObservations by classification:")

    for star_type, count in (
        merged_df["variable_type"].value_counts().items()
    ):
        print(f"{star_type}: {count:,}")

    print("\nSaved merged CSV:")
    print(output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Merge Gaia DR4 CSV files with variable-star labels."
    )

    parser.add_argument(
        "--cepheid",
        required=True,
        help="Path to Cepheid CSV"
    )

    parser.add_argument(
        "--rr-lyrae",
        required=True,
        help="Path to RR Lyrae CSV"
    )

    parser.add_argument(
        "--eclipsing-binary",
        required=True,
        help="Path to eclipsing binary CSV"
    )

    parser.add_argument(
        "--mira",
        required=True,
        help="Path to Mira CSV"
    )

    parser.add_argument(
        "--ellipsoidal",
        required=True,
        help="Path to ellipsoidal variable CSV"
    )

    parser.add_argument(
        "--rotational",
        required=True,
        help="Path to rotational variable CSV"
    )

    args = parser.parse_args()

    input_files = [
        (args.cepheid, "CEPHEID"),
        (args.rr_lyrae, "RR_LYRAE"),
        (args.eclipsing_binary, "ECLIPSING_BINARY"),
        (args.mira, "MIRA"),
        (args.ellipsoidal, "ELLIPSOIDAL"),
        (args.rotational, "ROTATIONAL")
    ]

    merge_csvs(input_files)


if __name__ == "__main__":
    main()