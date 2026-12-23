
import pandas as pd
import lsdb
from dask.distributed import Client


def main():

    # ---------------------------------------
    # 1. Read Gaia RR Lyrae CSV
    # ---------------------------------------

    gaia = pd.read_csv("gaia_rrlyrae.csv")

    gaia.columns = gaia.columns.str.strip().str.lower()

    required = ["source_id", "ra", "dec"]

    for col in required:
        if col not in gaia.columns:
            raise ValueError(
                f"Missing column: {col}. "
                f"Available columns: {gaia.columns.tolist()}"
            )

    gaia = gaia.dropna(subset=["source_id", "ra", "dec"])

    gaia["ra"] = pd.to_numeric(gaia["ra"])
    gaia["dec"] = pd.to_numeric(gaia["dec"])

    # If the CSV contains a Gaia best-class column,
    # verify that these really are RR Lyrae candidates.
    class_col = next(
        (
            c for c in [
                "classifier_best_class_name",
                "best_class_name"
            ]
            if c in gaia.columns
        ),
        None
    )

    if class_col:
        gaia = gaia[
            gaia[class_col].astype(str).str.upper() == "RR"
        ].copy()

    # Use the nominal Gaia classifier if both nominal
    # and cross-validation rows are present.
    if "classifier_name" in gaia.columns:
        if "Ovr" in gaia["classifier_name"].values:
            gaia = gaia[
                gaia["classifier_name"] == "Ovr"
            ].copy()

    print("Gaia candidates:", len(gaia))
    print("Duplicate source IDs:", gaia["source_id"].duplicated().sum())

    gaia = gaia.drop_duplicates(subset="source_id")

    # This file is assumed to contain RR-only candidates.
    gaia["variable_type"] = "RR"

    # ---------------------------------------
    # 2. Convert Gaia dataframe to LSDB
    # ---------------------------------------

    gaia_catalog = lsdb.from_dataframe(
        gaia,
        ra_column="ra",
        dec_column="dec",
        catalog_name="gaia_rrlyrae",
        margin_threshold=5.0
    )

    # ---------------------------------------
    # 3. Open ZTF DR24 light curves
    # ---------------------------------------

    ztf_catalog = lsdb.open_catalog(
        "s3://ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats",
        columns=[
            "objectid",
            "objra",
            "objdec",
            "filterid",
            "nepochs",
            "lightcurve"
        ]
    )

    # Restrict to ZTF r-band.
    ztf_r = ztf_catalog.query("filterid == 2")

    # ---------------------------------------
    # 4. Cross-match
    # ---------------------------------------

    print("\nPreparing Gaia-ZTF cross-match...")

    matched_catalog = gaia_catalog.crossmatch(
        ztf_r,
        n_neighbors=1,
        radius_arcsec=1.0
    )

    # processes=False avoids the Windows
    # multiprocessing bootstrapping problem.
    with Client(
        processes=False,
        n_workers=1,
        threads_per_worker=2,
        dashboard_address=None
    ):
        matches = matched_catalog.compute()

    print("\nMatching complete.")
    print("Matched ZTF objects:", len(matches))

    print("\nAvailable output columns:")
    print(matches.columns.tolist())

    # ---------------------------------------
    # 5. Save results
    # ---------------------------------------

    # Parquet retains the nested light-curve data.
    matches.to_parquet("rrlyrae_ztf_matches.parquet")

    # Also save a simpler CSV for inspecting matches.
    useful_columns = [
        "source_id",
        "variable_type",
        "ra",
        "dec",
        "objectid",
        "objra",
        "objdec",
        "filterid",
        "nepochs",
        "_dist_arcsec"
    ]

    available = [
        c for c in useful_columns
        if c in matches.columns
    ]

    matches[available].to_csv(
        "rrlyrae_ztf_match_summary.csv",
        index=False
    )

    print("\nSaved:")
    print("rrlyrae_ztf_matches.parquet")
    print("rrlyrae_ztf_match_summary.csv")


if __name__ == "__main__":
    main()
