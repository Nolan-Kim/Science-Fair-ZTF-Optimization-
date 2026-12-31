
from pathlib import Path
from datetime import datetime

import pandas as pd


#csv merger

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "new_data"

INPUT_FILES = [
    DATA_DIR / "cepheid.csv",
    DATA_DIR / "rr_lyrae.csv",
    DATA_DIR / "eclipsing_binary.csv"
]


def merge_csvs():

    print("\nGAIA DR4 CSV MERGER")
    print("=" * 55)

    datasets = []
    reference_columns = None

    #load files

    for file_path in INPUT_FILES:

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing input file: {file_path}"
            )

        print(f"\nLoading: {file_path.name}")

        df = pd.read_csv(
            file_path,
            dtype={"source_id": "string"}
        )

        print(f"Observations: {len(df):,}")
        print(f"Unique stars: {df['source_id'].nunique():,}")

        #check matching headers
        if reference_columns is None:
            reference_columns = list(df.columns)

        elif list(df.columns) != reference_columns:
            raise ValueError(
                f"Column mismatch in {file_path.name}.\n"
                "All three files must have identical columns "
                "in identical order."
            )

        if df["source_id"].isna().any():
            raise ValueError(
                f"Missing source_id values in {file_path.name}"
            )

        datasets.append(df)

    #merge data

    print("\nMerging datasets...")

    merged_df = pd.concat(
        datasets,
        ignore_index=True
    )

    #check duplicates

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

    #make unique output

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        DATA_DIR /
        f"gaia_merged_{timestamp}.csv"
    )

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

    #summary
    print("\n" + "=" * 55)
    print("MERGING COMPLETE")
    print("=" * 55)

    print(
        f"Total observations: {len(merged_df):,}"
    )

    print(
        f"Total unique stars: "
        f"{merged_df['source_id'].nunique():,}"
    )

    print("\nObservations by source file:")

    for file_path, df in zip(INPUT_FILES, datasets):
        print(
            f"{file_path.name}: {len(df):,}"
        )

    print("\nSaved merged CSV:")
    print(output_path)


if __name__ == "__main__":
    merge_csvs()