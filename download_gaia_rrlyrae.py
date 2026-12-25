
import pandas as pd
import numpy as np
import time
import re

from pathlib import Path
from astroquery.gaia import Gaia



INPUT_CANDIDATES = [
    Path("gaia_dr4_rrlyrae/rrlyrae_metadata.csv"),
    Path("gaia_rrlyrae.csv"),
    Path("gaia_RR_candidates.csv"),
    Path("gaia_rrlyrae_1000.csv"),
    Path("O-result.csv")
]

INPUT_CSV = next(
    (p for p in INPUT_CANDIDATES if p.exists()),
    None
)

OUTPUT_DIR = Path("gaia_rrlyrae_download_standardized")
OUTPUT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 5
METADATA_BATCH_SIZE = 200
MAX_RETRIES = 3
MAX_STARS = 1000

OUTPUT_CSV = OUTPUT_DIR / "rrlyrae_G_epoch_observations.csv"
METADATA_CSV = OUTPUT_DIR / "rrlyrae_metadata_with_subtypes.csv"
SUMMARY_CSV = OUTPUT_DIR / "rrlyrae_summary.csv"
FAILED_CSV = OUTPUT_DIR / "failed_source_ids.csv"
MISSING_CSV = OUTPUT_DIR / "missing_subtype_metadata.csv"

VALID_SUBTYPES = {"RRAB", "RRC", "RRD"}



def normalize_id(value):
    """Convert a Gaia source ID to an exact integer string."""

    if pd.isna(value):
        return None

    return str(int(float(value))) if isinstance(
        value, (float, np.floating)
    ) else str(value).strip()


def find_column(columns, possible_names):

    lookup = {
        str(column).lower(): column
        for column in columns
    }

    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def table_to_dataframe(table):

    if hasattr(table, "to_table"):
        table = table.to_table()

    if isinstance(table, pd.DataFrame):
        return table.copy()

    return table.to_pandas()


def extract_source_id(filename):

    numbers = re.findall(
        r"(?<!\d)\d{15,20}(?!\d)",
        str(filename)
    )

    return numbers[-1] if numbers else None



def load_gaia_candidates():

    if INPUT_CSV is None:

        raise FileNotFoundError(
            "Could not locate your Gaia CSV.\n"
            "Put it in your project folder or edit "
            "INPUT_CANDIDATES near the top of this script."
        )

    print("Reading:", INPUT_CSV)

    gaia = pd.read_csv(INPUT_CSV, dtype={"source_id": "string"})

    gaia.columns = [
        str(column).strip().lower()
        for column in gaia.columns
    ]

    if "source_id" not in gaia.columns:

        raise ValueError(
            "Your CSV needs a source_id column.\n"
            f"Available columns: {gaia.columns.tolist()}"
        )

    gaia["source_id"] = gaia["source_id"].apply(normalize_id)

    gaia = gaia.dropna(subset=["source_id"])

    gaia = gaia.drop_duplicates(
        subset=["source_id"]
    )


    gaia = gaia.head(MAX_STARS).copy()

    print("Unique Gaia candidates:", len(gaia))

    return gaia



def query_subtype_metadata(source_ids):

    all_results = []

    print("\nRetrieving RR Lyrae subtype classifications...")

    for start in range(
        0,
        len(source_ids),
        METADATA_BATCH_SIZE
    ):

        batch = source_ids[
            start:start + METADATA_BATCH_SIZE
        ]

        id_list = ",".join(batch)

        query = f"""
        SELECT
            source_id,
            best_classification,
            pf

        FROM gaiadr4.vari_rrlyrae

        WHERE source_id IN ({id_list})
        """

        for attempt in range(1, MAX_RETRIES + 1):

            try:

                job = Gaia.launch_job_async(
                    query,
                    dump_to_file=False,
                    verbose=False
                )

                results = job.get_results().to_pandas()

                if not results.empty:
                    all_results.append(results)

                print(
                    f"Subtype metadata batch "
                    f"{start // METADATA_BATCH_SIZE + 1} complete."
                )

                break

            except Exception as error:

                print(
                    f"Metadata query failed "
                    f"(attempt {attempt}): {error}"
                )

                if attempt < MAX_RETRIES:
                    time.sleep(10 * attempt)

                else:
                    raise RuntimeError(
                        "Could not retrieve RR Lyrae subtype metadata."
                    )

    if not all_results:

        raise RuntimeError(
            "No matching records found in gaiadr4.vari_rrlyrae."
        )

    metadata = pd.concat(
        all_results,
        ignore_index=True
    )

    metadata.columns = [
        str(column).lower()
        for column in metadata.columns
    ]

    metadata["source_id"] = (
        metadata["source_id"].apply(normalize_id)
    )

    metadata["subtype"] = (
        metadata["best_classification"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    metadata["period_days"] = pd.to_numeric(
        metadata["pf"],
        errors="coerce"
    )

    metadata["variable_type"] = "RR Lyrae"

    metadata = metadata[
        metadata["subtype"].isin(VALID_SUBTYPES)
    ].copy()

    metadata = metadata.drop_duplicates(
        subset=["source_id"]
    )

    return metadata[
        [
            "source_id",
            "variable_type",
            "subtype",
            "period_days"
        ]
    ]



failed_ids = set()


def download_batch(source_ids):

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"Requesting {len(source_ids)} stars "
                f"(attempt {attempt}/{MAX_RETRIES})"
            )

            products = Gaia.load_data(
                ids=[int(x) for x in source_ids],

                data_release="Gaia DR4",

                data_structure="DATAMODEL_STANDARD",

                retrieval_type="EPOCH_PHOTOMETRY",

                linking_parameter="SOURCE_ID",

                valid_data=True,

                format="votable",

                dump_to_file=False,

                verbose=False
            )

            return products

        except Exception as error:

            print("Download error:", error)

            if attempt < MAX_RETRIES:

                wait = 10 * (2 ** (attempt - 1))

                print(f"Retrying in {wait} seconds...")

                time.sleep(wait)


    if len(source_ids) > 1:

        midpoint = len(source_ids) // 2

        print("Splitting batch into smaller requests...")

        first = download_batch(source_ids[:midpoint])
        second = download_batch(source_ids[midpoint:])

        first.update(second)

        return first

    failed_ids.add(source_ids[0])

    print("Could not retrieve:", source_ids[0])

    return {}



def extract_products(products, requested_ids, metadata_lookup):

    extracted = []

    for filename, tables in products.items():

        if not isinstance(tables, (list, tuple)):
            tables = [tables]

        filename_id = extract_source_id(filename)

        for table in tables:

            frame = table_to_dataframe(table)

            if frame.empty:
                continue

            frame.columns = [
                str(column).lower()
                for column in frame.columns
            ]

            time_col = find_column(
                frame.columns,
                ["g_obs_time", "g_transit_time"]
            )

            mag_col = find_column(
                frame.columns,
                ["g_mag", "g_transit_mag"]
            )

            if time_col is None or mag_col is None:

                raise ValueError(
                    "Could not identify Gaia G-band columns.\n"
                    f"Available columns: {frame.columns.tolist()}"
                )

            source_col = find_column(
                frame.columns,
                ["source_id"]
            )


            if source_col is not None:

                frame["_source_id"] = (
                    frame[source_col].apply(normalize_id)
                )

            elif filename_id is not None:

                frame["_source_id"] = filename_id

            elif len(requested_ids) == 1:

                frame["_source_id"] = requested_ids[0]

            else:

                print(
                    "Could not determine source ID:",
                    filename
                )

                continue


            optional_columns = {
                "g_flux": "g_flux",
                "g_flux_error": "g_flux_error",
                "g_flux_over_error": "g_flux_over_error",
                "g_n_obs": "g_n_obs"
            }

            for source_id, star in frame.groupby("_source_id"):

                source_id = str(source_id)

                if source_id not in metadata_lookup:
                    continue

                star_metadata = metadata_lookup[source_id]

                observations = pd.DataFrame({

                    "source_id": source_id,

                    "time_days": pd.to_numeric(
                        star[time_col],
                        errors="coerce"
                    ).to_numpy(),

                    "g_magnitude": pd.to_numeric(
                        star[mag_col],
                        errors="coerce"
                    ).to_numpy()
                })


                for original, output in optional_columns.items():

                    if original in star.columns:

                        observations[output] = pd.to_numeric(
                            star[original],
                            errors="coerce"
                        ).to_numpy()


                observations["variable_type"] = "RR Lyrae"

                observations["subtype"] = (
                    star_metadata["subtype"]
                )

                observations["period_days"] = (
                    star_metadata["period_days"]
                )


                observations = observations.replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                observations = observations.dropna(
                    subset=["time_days", "g_magnitude"]
                )

                if observations.empty:
                    continue

                observations = observations.sort_values(
                    "time_days"
                )

                extracted.append(observations)

    if not extracted:
        return pd.DataFrame()

    result = pd.concat(
        extracted,
        ignore_index=True
    )

    first_columns = [
        "source_id",
        "time_days",
        "g_magnitude",
        "variable_type",
        "subtype",
        "period_days"
    ]

    remaining_columns = [
        column
        for column in result.columns
        if column not in first_columns
    ]

    result = result[
        first_columns + remaining_columns
    ]

    return result



def save_checkpoint(data):

    if data.empty:
        return


    write_header = not OUTPUT_CSV.exists()

    data.to_csv(
        OUTPUT_CSV,
        mode="a",
        header=write_header,
        index=False
    )




def main():


    gaia = load_gaia_candidates()

    input_ids = gaia["source_id"].tolist()


    metadata = query_subtype_metadata(input_ids)


    missing = gaia[
        ~gaia["source_id"].isin(metadata["source_id"])
    ]

    if not missing.empty:

        missing.to_csv(
            MISSING_CSV,
            index=False
        )

        print(
            "\nCandidates without a confirmed RR subtype:",
            len(missing)
        )

    metadata.to_csv(
        METADATA_CSV,
        index=False
    )

    print("\nSubtype distribution:")

    print(
        metadata["subtype"].value_counts()
    )

    print(
        "\nCandidates with Gaia RR subtype:",
        len(metadata)
    )

    metadata_lookup = (
        metadata.set_index("source_id").to_dict("index")
    )

    source_ids = metadata["source_id"].tolist()


    completed_ids = set()

    if OUTPUT_CSV.exists():

        existing = pd.read_csv(
            OUTPUT_CSV,
            usecols=["source_id"],
            dtype={"source_id": "string"}
        )

        completed_ids = set(
            existing["source_id"].dropna().tolist()
        )

        print(
            "\nPreviously completed stars:",
            len(completed_ids)
        )

    remaining_ids = [
        source_id
        for source_id in source_ids
        if source_id not in completed_ids
    ]

    print(
        "Stars remaining to download:",
        len(remaining_ids)
    )

    for start in range(0, len(remaining_ids), BATCH_SIZE):

        batch_number = start // BATCH_SIZE + 1

        batch_ids = remaining_ids[
            start:start + BATCH_SIZE
        ]

        print(
            f"\n========== BATCH {batch_number} "
            f"({len(batch_ids)} stars) =========="
        )

        products = download_batch(batch_ids)

        if not products:
            print("No products returned.")
            continue

        print(
            "DataLink products received:",
            len(products)
        )

        observations = extract_products(
            products,
            batch_ids,
            metadata_lookup
        )

        if observations.empty:

            print("No usable observations in this batch.")

        else:

            save_checkpoint(observations)

            print(
                "Stars extracted:",
                observations["source_id"].nunique()
            )

            print(
                "Observations extracted:",
                len(observations)
            )

        time.sleep(2)

    if not OUTPUT_CSV.exists():

        raise RuntimeError(
            "No light curves were downloaded. "
            "Check the DataLink errors."
        )

    observations = pd.read_csv(
        OUTPUT_CSV,
        dtype={"source_id": "string"}
    )


    observations = observations.drop_duplicates(
        subset=["source_id", "time_days"]
    )

    observations.to_csv(
        OUTPUT_CSV,
        index=False
    )

    summary = (
        observations
        .groupby(
            [
                "source_id",
                "variable_type",
                "subtype",
                "period_days"
            ],
            dropna=False
        )
        .agg(
            n_observations=("g_magnitude", "count"),
            first_observation=("time_days", "min"),
            last_observation=("time_days", "max")
        )
        .reset_index()
    )

    summary.to_csv(
        SUMMARY_CSV,
        index=False
    )


    successful_ids = set(
        observations["source_id"].dropna().tolist()
    )

    no_curve_ids = [
        source_id
        for source_id in source_ids
        if source_id not in successful_ids
    ]

    pd.DataFrame({
        "source_id": sorted(set(no_curve_ids))
    }).to_csv(
        FAILED_CSV,
        index=False
    )

    print("\n========================================")
    print("DOWNLOAD FINISHED")
    print("========================================")

    print("Gaia candidates:", len(input_ids))
    print("Confirmed RR subtype records:", len(metadata))
    print("Stars with usable light curves:", len(successful_ids))
    print("Stars without usable curves:", len(no_curve_ids))
    print("Total observations:", len(observations))

    print("\nSubtype counts in downloaded data:")

    print(
        observations.groupby(
            ["variable_type", "subtype"]
        )["source_id"].nunique()
    )

    print("\nFiles saved:")

    print(OUTPUT_CSV.resolve())
    print(METADATA_CSV.resolve())
    print(SUMMARY_CSV.resolve())
    print(FAILED_CSV.resolve())

    print("\n========================================")


if __name__ == "__main__":
    main()
