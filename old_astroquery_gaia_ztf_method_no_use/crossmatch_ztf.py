
import pandas as pd
import lsdb
from dask.distributed import Client


def main():



    gaia = pd.read_csv("gaia_rrlyrae.csv")


    required = [
        "source_id",
        "ra",
        "dec",
        "pmra",
        "pmdec",
        "classifier_best_class_name",
        "classifier_best_class_prob"
    ]

    for col in required:
        if col not in gaia.columns:
            raise ValueError(f"Missing column: {col}")

    if not (gaia["classifier_best_class_name"] == "RR").all():
        raise ValueError("The file contains unexpected class labels.")


    gaia["variable_type"] = "RR"

    print("Gaia stars loaded:", len(gaia))
    print("Preparing Gaia spatial catalog...")


    gaia_catalog = lsdb.from_dataframe(
        gaia,
        ra_column="ra",
        dec_column="dec",
        catalog_name="gaia_rrlyrae",
        margin_threshold=5.0
    )


    ztf_catalog = lsdb.open_catalog(
        "s3://ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats",

        columns=[
            "objectid",
            "objra",
            "objdec",
            "filterid",
            "nepochs"
        ]
    )

    print("ZTF catalog opened.")


    ztf_r = ztf_catalog.query("filterid == 2")



    print("Starting cross-match...")


    matched_catalog = gaia_catalog.crossmatch(
        ztf_r,

        n_neighbors=1,
        radius_arcsec=1.0,


        how="left",

        suffixes=("_gaia", "_ztf")
    )

    with Client(
        processes=False,
        n_workers=1,
        threads_per_worker=2,
        dashboard_address=":8790"
    ):
        matches = matched_catalog.compute()



    print("\nCross-match completed.")

    print("Output columns:")
    print(matches.columns.tolist())

    objectid_col = next(
        (c for c in matches.columns if c.startswith("objectid")),
        None
    )

    if objectid_col is None:
        raise RuntimeError("Could not find the ZTF object ID column.")

    number_matched = matches[objectid_col].notna().sum()
    number_unmatched = len(matches) - number_matched

    print("\nGaia candidates:", len(gaia))
    print("ZTF matches:", number_matched)
    print("Unmatched Gaia stars:", number_unmatched)

    matches.to_parquet(
        "rrlyrae_ztf_matches.parquet",
        index=False
    )

    summary_columns = [
        c for c in matches.columns
        if "lightcurve" not in c.lower()
    ]

    matches[summary_columns].to_csv(
        "rrlyrae_ztf_match_summary.csv",
        index=False
    )

    print("\nSuccessfully saved:")
    print("rrlyrae_ztf_matches.parquet")
    print("rrlyrae_ztf_match_summary.csv")


if __name__ == "__main__":
    main()
