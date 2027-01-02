import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent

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
    "ECLIPSING_BINARY",
    "MIRA",
    "ELLIPSOIDAL",
    "ROTATIONAL"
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

    if min_observations < 1:
        raise ValueError(
            "Minimum observations must be at least 1."
        )

    print("\nGaia DR4 observation reduction")
    print(f"Input: {input_path}")
    print(f"Removal percentage: {removal_percent}%")
    print(f"Minimum usable G observations: {min_observations}")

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

    df["source_id"] = df["source_id"].str.strip()

    if df["source_id"].isna().any() or df["source_id"].eq("").any():
        raise ValueError(
            "CSV contains missing or empty source_id values."
        )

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

    # Identify rows with usable G-band measurements.
    df["_usable_g"] = (
        pd.to_numeric(df["g_obs_time"], errors="coerce").notna()
        & pd.to_numeric(df["g_mag"], errors="coerce").notna()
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

    rng = np.random.default_rng(seed)

    retained_indices = []
    star_statistics = []

    print("\nReducing observations for individual stars...")

    for source_id, group in df.groupby(
        "source_id",
        sort=False
    ):

        original_count = len(group)
        usable_g_count = int(group["_usable_g"].sum())

        if usable_g_count < min_observations:
            raise ValueError(
                f"Star {source_id} has only {usable_g_count} "
                f"usable G observations. Minimum required: "
                f"{min_observations}."
            )

        requested_remove = int(
            round(original_count * removal_percent / 100)
        )

        # Preserve enough usable G rows for feature extraction.
        usable_indices = group.index[group["_usable_g"]].to_numpy()
        other_indices = group.index[~group["_usable_g"]].to_numpy()

        maximum_g_remove = max(
            0,
            usable_g_count - min_observations
        )

        actual_g_remove = min(
            requested_remove,
            maximum_g_remove
        )

        selected_g = rng.choice(
            usable_indices,
            size=usable_g_count - actual_g_remove,
            replace=False
        )

        remaining_remove = requested_remove - actual_g_remove

        # Remove additional non-G rows if available.
        actual_other_remove = min(
            remaining_remove,
            len(other_indices)
        )

        if actual_other_remove > 0:
            selected_other = rng.choice(
                other_indices,
                size=len(other_indices) - actual_other_remove,
                replace=False
            )
        else:
            selected_other = other_indices

        selected_indices = np.concatenate(
            [selected_g, selected_other]
        )

        retained_indices.extend(selected_indices.tolist())

        retained_count = len(selected_indices)

        star_statistics.append({
            "source_id": source_id,
            "variable_type": group["variable_type"].iloc[0],
            "original_observations": original_count,
            "original_usable_g": usable_g_count,
            "retained_observations": retained_count,
            "retained_usable_g": len(selected_g),
            "removed_observations": original_count - retained_count
        })

    reduced_df = df.loc[retained_indices].copy()

    reduced_df.sort_index(inplace=True)
    reduced_df.drop(columns=["_usable_g"], inplace=True)

    output_path = generate_unique_output_path(
        input_path,
        removal_percent
    )

    reduced_df.to_csv(
        output_path,
        index=False
    )

    removed_rows = original_rows - len(reduced_df)

    actual_percentage = (
        removed_rows / original_rows * 100
        if original_rows > 0 else 0
    )

    stats_df = pd.DataFrame(star_statistics)

    print("\nReduction complete")

    print(f"Original observations: {original_rows:,}")
    print(f"Removed observations: {removed_rows:,}")
    print(f"Remaining observations: {len(reduced_df):,}")
    print(f"Actual reduction: {actual_percentage:.2f}%")

    print(f"\nStars processed: {unique_stars:,}")

    print("\nReduced observations by classification:")

    for star_type, group in stats_df.groupby("variable_type"):

        print(f"\n{star_type}")
        print(f"Stars: {len(group):,}")

        print(
            f"Average original observations: "
            f"{group['original_observations'].mean():.2f}"
        )

        print(
            f"Average retained observations: "
            f"{group['retained_observations'].mean():.2f}"
        )

        print(
            f"Average retained usable G observations: "
            f"{group['retained_usable_g'].mean():.2f}"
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
        help="Minimum usable G observations retained per star."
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