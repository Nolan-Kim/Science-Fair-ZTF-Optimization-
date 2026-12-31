import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent

# Required Gaia DR4 columns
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
    "xp_ccd_info_flags",
    "variable_type"
]

VALID_CLASSES = {
    "CEPHEID",
    "RR_LYRAE",
    "ECLIPSING_BINARY"
}


def generate_unique_output_path(input_path, percent):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    base_name = (
        f"{input_path.stem}_reduced_{percent:g}pct_{timestamp}"
    )

    output_path = input_path.parent / f"{base_name}.csv"

    counter = 1

    while output_path.exists():
        output_path = (
            input_path.parent /
            f"{base_name}_{counter}.csv"
        )
        counter += 1

    return output_path


def reduce_observations(
    input_path,
    removal_percent,
    min_observations=5,
    seed=None
):

    input_path = Path(input_path)

    if not input_path.is_absolute():
        input_path = PROJECT_DIR / input_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    if not 0 <= removal_percent <= 100:
        raise ValueError(
            "Removal percentage must be between 0 and 100."
        )

    if min_observations < 0:
        raise ValueError(
            "Minimum observations cannot be negative."
        )

    print("\nGAIA DR4 OBSERVATION REDUCTION")
    print("=" * 55)

    print(f"Input: {input_path}")
    print(f"Removal percentage: {removal_percent}%")
    print(f"Minimum retained rows per star: {min_observations}")

    # Load merged dataset
    print("\nLoading merged CSV...")

    df = pd.read_csv(
        input_path,
        dtype={"source_id": "string"}
    )

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + ", ".join(missing_columns)
        )

    if df["source_id"].isna().any():
        raise ValueError(
            "CSV contains missing source_id values."
        )

    # Standardize and validate classification labels
    df["variable_type"] = (
        df["variable_type"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    if df["variable_type"].isna().any():
        raise ValueError(
            "CSV contains missing variable_type values."
        )

    invalid_classes = (
        set(df["variable_type"].unique()) - VALID_CLASSES
    )

    if invalid_classes:
        raise ValueError(
            f"Unknown variable_type values: {invalid_classes}"
        )

    # Verify that each star has exactly one classification
    classes_per_star = (
        df.groupby("source_id")["variable_type"].nunique()
    )

    conflicting_stars = classes_per_star[
        classes_per_star > 1
    ]

    if len(conflicting_stars) > 0:
        raise ValueError(
            f"{len(conflicting_stars)} stars have conflicting "
            "variable_type labels."
        )

    original_rows = len(df)
    unique_stars = df["source_id"].nunique()

    print(f"Total observations: {original_rows:,}")
    print(f"Unique stars: {unique_stars:,}")

    print("\nStars by classification:")

    for star_type, count in (
        df.groupby("variable_type")["source_id"].nunique().items()
    ):
        print(f"{star_type}: {count:,}")

    # Randomly reduce observations independently for each star
    rng = np.random.default_rng(seed)

    retained_indices = []
    star_statistics = []

    print("\nReducing observations for individual stars...")

    for source_id, group in df.groupby(
        "source_id",
        sort=False
    ):

        original_count = len(group)

        requested_remove = int(
            round(original_count * removal_percent / 100)
        )

        maximum_remove = max(
            0,
            original_count - min(
                min_observations,
                original_count
            )
        )

        actual_remove = min(
            requested_remove,
            maximum_remove
        )

        retained_count = original_count - actual_remove

        selected_positions = rng.choice(
            original_count,
            size=retained_count,
            replace=False
        )

        selected_indices = group.index[selected_positions]

        retained_indices.extend(selected_indices.tolist())

        star_statistics.append({
            "source_id": source_id,
            "variable_type": group["variable_type"].iloc[0],
            "original_observations": original_count,
            "removed_observations": actual_remove,
            "retained_observations": retained_count
        })

    # Create reduced dataset
    reduced_df = df.loc[retained_indices].copy()

    # Restore original ordering
    reduced_df.sort_index(inplace=True)

    # Generate unique output
    output_path = generate_unique_output_path(
        input_path,
        removal_percent
    )

    reduced_df.to_csv(
        output_path,
        index=False
    )

    # Calculate statistics
    removed_rows = original_rows - len(reduced_df)

    actual_percentage = (
        removed_rows / original_rows * 100
        if original_rows > 0 else 0
    )

    stats_df = pd.DataFrame(star_statistics)

    print("\n" + "=" * 55)
    print("REDUCTION COMPLETE")
    print("=" * 55)

    print(f"Original observations: {original_rows:,}")
    print(f"Removed observations: {removed_rows:,}")
    print(f"Remaining observations: {len(reduced_df):,}")
    print(f"Actual reduction: {actual_percentage:.2f}%")

    print(f"\nStars processed: {unique_stars:,}")

    print("\nReduced observations by classification:")

    for star_type, group in stats_df.groupby("variable_type"):

        print(f"\n{star_type}")
        print(
            f"Stars: {len(group):,}"
        )
        print(
            f"Average original observations: "
            f"{group['original_observations'].mean():.2f}"
        )
        print(
            f"Average retained observations: "
            f"{group['retained_observations'].mean():.2f}"
        )

    print("\nNew CSV saved to:")
    print(output_path)

    return output_path


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Randomly reduce Gaia DR4 observations "
            "for each star in a merged, labelled CSV."
        )
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the merged Gaia DR4 CSV."
    )

    parser.add_argument(
        "--percent",
        type=float,
        required=True,
        help="Percentage of observations to remove."
    )

    parser.add_argument(
        "--min-observations",
        type=int,
        default=5,
        help="Minimum rows retained per star. Default: 5."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility."
    )

    args = parser.parse_args()

    reduce_observations(
        input_path=args.input,
        removal_percent=args.percent,
        min_observations=args.min_observations,
        seed=args.seed
    )