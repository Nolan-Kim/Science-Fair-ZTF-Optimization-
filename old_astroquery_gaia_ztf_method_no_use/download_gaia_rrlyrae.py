
import pandas as pd
import numpy as np
import time
import re
import os
import json

from pathlib import Path
from astroquery.gaia import Gaia



INPUT_CANDIDATES = [
    Path("gaia_dr4_rrlyrae/rrlyrae_metadata.csv"),
    Path("gaia_rrlyrae.csv"),
    Path("gaia_RR_candidates.csv"),
    Path("gaia_rrlyrae_1000.csv"),
    Path("O-result.csv")
]

MAX_STARS = 1000

BATCH_SIZE = 5
METADATA_BATCH_SIZE = 200
MAX_RETRIES = 3

RETRY_NO_DATA = False

OUTPUT_DIR = Path("gaia_rrlyrae_resumable")

CHECKPOINT_DIR = OUTPUT_DIR / "source_checkpoints"
NO_DATA_DIR = OUTPUT_DIR / "no_data"

METADATA_CACHE = OUTPUT_DIR / "rrlyrae_metadata.csv"

FINAL_CSV = OUTPUT_DIR / "rrlyrae_G_epoch_observations.csv"
SUMMARY_CSV = OUTPUT_DIR / "rrlyrae_summary.csv"
STATUS_CSV = OUTPUT_DIR / "download_status.csv"

OUTPUT_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)
NO_DATA_DIR.mkdir(exist_ok=True)

VALID_SUBTYPES = {"RRAB", "RRC", "RRD"}


def normalize_id(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def atomic_save_csv(data, path):

    """
    Write to a temporary file first.
    Replace the destination only after writing succeeds.
    """

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    data.to_csv(
        temporary_path,
        index=False
    )

    os.replace(
        temporary_path,
        path
    )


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

    if isinstance(table, pd.DataFrame):
        return table.copy()

    if hasattr(table, "to_table"):
        table = table.to_table()

    if hasattr(table, "to_pandas"):
        return table.to_pandas()

    raise TypeError(
        f"Unsupported Gaia table object: {type(table)}"
    )


def get_source_filename(source_id):

    return CHECKPOINT_DIR / f"source_{source_id}.csv"


def get_no_data_filename(source_id):

    return NO_DATA_DIR / f"source_{source_id}.json"


def save_source_checkpoint(source_id, observations):

    """
    Save one complete star immediately.
    A completed file means this star does not need
    to be downloaded again.
    """

    path = get_source_filename(source_id)

    observations = observations.sort_values(
        "time_days"
    )

    atomic_save_csv(
        observations,
        path
    )

    print(
        f"CHECKPOINT SAVED: {source_id} "
        f"({len(observations)} observations)"
    )


def mark_no_data(source_id, reason):

    path = get_no_data_filename(source_id)

    temporary_path = path.with_suffix(".json.tmp")

    with open(temporary_path, "w") as file:

        json.dump(
            {
                "source_id": source_id,
                "reason": reason
            },
            file,
            indent=2
        )

    os.replace(
        temporary_path,
        path
    )


def load_candidates():

    input_file = next(
        (
            path for path in INPUT_CANDIDATES
            if path.exists()
        ),
        None
    )

    if input_file is None:

        raise FileNotFoundError(
            "Could not locate your Gaia CSV. "
            "Add its path to INPUT_CANDIDATES."
        )

    print("Loading Gaia candidates:", input_file)

    gaia = pd.read_csv(
        input_file,
        dtype={"source_id": "string"}
    )

    gaia.columns = [
        str(column).strip().lower()
        for column in gaia.columns
    ]

    if "source_id" not in gaia.columns:

        raise ValueError(
            "Your CSV must contain a source_id column."
        )

    gaia["source_id"] = (
        gaia["source_id"].apply(normalize_id)
    )

    gaia = gaia.dropna(
        subset=["source_id"]
    )

    gaia = gaia.drop_duplicates(
        subset=["source_id"]
    )

    gaia = gaia.head(MAX_STARS)

    print("Unique Gaia candidates:", len(gaia))

    return gaia["source_id"].tolist()



def load_subtype_metadata(source_ids):

    if METADATA_CACHE.exists():

        metadata = pd.read_csv(
            METADATA_CACHE,
            dtype={"source_id": "string"}
        )

        metadata.columns = [
            str(c).lower() for c in metadata.columns
        ]

        metadata["source_id"] = (
            metadata["source_id"].apply(normalize_id)
        )

    else:

        metadata = pd.DataFrame(
            columns=[
                "source_id",
                "variable_type",
                "subtype",
                "period_days"
            ]
        )

    known_ids = set(metadata["source_id"].dropna())

    missing_ids = [
        sid for sid in source_ids
        if sid not in known_ids
    ]

    print(
        "\nSubtype records already cached:",
        len(known_ids)
    )

    print(
        "Subtype records still needed:",
        len(missing_ids)
    )

    for start in range(
        0,
        len(missing_ids),
        METADATA_BATCH_SIZE
    ):

        batch = missing_ids[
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

        results = None

        for attempt in range(1, MAX_RETRIES + 1):

            try:

                job = Gaia.launch_job_async(
                    query,
                    dump_to_file=False,
                    verbose=False
                )

                results = job.get_results().to_pandas()

                break

            except Exception as error:

                print(
                    f"Metadata query failed "
                    f"(attempt {attempt}): {error}"
                )

                if attempt < MAX_RETRIES:
                    time.sleep(10 * attempt)

        if results is None:

            raise RuntimeError(
                "Could not retrieve subtype metadata. "
                "Rerun the script to try again."
            )

        if results.empty:
            continue

        results.columns = [
            str(c).lower() for c in results.columns
        ]

        results["source_id"] = (
            results["source_id"].apply(normalize_id)
        )

        results["subtype"] = (
            results["best_classification"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        results["period_days"] = pd.to_numeric(
            results["pf"],
            errors="coerce"
        )

        results["variable_type"] = "RR Lyrae"

        new_metadata = results[
            [
                "source_id",
                "variable_type",
                "subtype",
                "period_days"
            ]
        ]

        metadata = pd.concat(
            [metadata, new_metadata],
            ignore_index=True
        )

        metadata = metadata.drop_duplicates(
            subset=["source_id"],
            keep="last"
        )

        atomic_save_csv(
            metadata,
            METADATA_CACHE
        )

        print(
            "Metadata checkpoint saved:",
            len(metadata)
        )

        time.sleep(2)

    metadata = metadata[
        metadata["subtype"].isin(VALID_SUBTYPES)
    ].copy()

    return metadata



def request_products(source_ids):

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"Requesting {len(source_ids)} stars "
                f"(attempt {attempt}/{MAX_RETRIES})"
            )

            products = Gaia.load_data(
                ids=[int(sid) for sid in source_ids],

                data_release="Gaia DR4",

                data_structure="DATAMODEL_STANDARD",

                retrieval_type="EPOCH_PHOTOMETRY",

                linking_parameter="SOURCE_ID",

                valid_data=True,

                format="votable",

                dump_to_file=False,

                verbose=False
            )

            return products, set()

        except Exception as error:

            print("Gaia connection error:", error)

            if attempt < MAX_RETRIES:

                wait = 10 * (2 ** (attempt - 1))

                print(f"Retrying in {wait} seconds...")

                time.sleep(wait)


    if len(source_ids) > 1:

        midpoint = len(source_ids) // 2

        print("Splitting batch...")

        first_products, first_failed = request_products(
            source_ids[:midpoint]
        )

        second_products, second_failed = request_products(
            source_ids[midpoint:]
        )

        first_products.update(second_products)

        return (
            first_products,
            first_failed | second_failed
        )

    print("Source failed:", source_ids[0])

    return {}, {source_ids[0]}




def extract_products(products, requested_ids, metadata_lookup):

    extracted = {}

    requested_set = set(requested_ids)

    for filename, tables in products.items():

        if not isinstance(tables, (list, tuple)):
            tables = [tables]


        filename_id = None

        for source_id in requested_ids:

            pattern = rf"(?<!\d){re.escape(source_id)}(?!\d)"

            if re.search(pattern, str(filename)):

                filename_id = source_id
                break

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
                ["g_obs_time"]
            )

            mag_col = find_column(
                frame.columns,
                ["g_mag"]
            )

            if time_col is None or mag_col is None:

                raise ValueError(
                    "Could not identify G-band columns.\n"
                    f"Available columns: {frame.columns.tolist()}"
                )

            source_col = find_column(
                frame.columns,
                ["source_id"]
            )

            if (
                source_col is not None
                and frame[source_col].notna().any()
            ):

                frame["_source_id"] = (
                    frame[source_col].apply(normalize_id)
                )

                groups = frame.groupby(
                    "_source_id"
                )

            elif filename_id is not None:

                frame["_source_id"] = filename_id

                groups = frame.groupby(
                    "_source_id"
                )

            elif len(requested_ids) == 1:

                frame["_source_id"] = requested_ids[0]

                groups = frame.groupby(
                    "_source_id"
                )

            else:

                raise ValueError(
                    "Could not identify which Gaia source "
                    f"belongs to product {filename}."
                )

            for source_id, star in groups:

                source_id = str(source_id)

                if source_id not in requested_set:
                    continue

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

                optional_columns = [
                    "g_flux",
                    "g_flux_error",
                    "g_flux_over_error",
                    "g_n_obs"
                ]

                for column in optional_columns:

                    if column in star.columns:

                        observations[column] = pd.to_numeric(
                            star[column],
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
                    subset=[
                        "time_days",
                        "g_magnitude"
                    ]
                )

                if observations.empty:
                    continue

                extracted.setdefault(
                    source_id,
                    []
                ).append(observations)


    final = {}

    for source_id, parts in extracted.items():

        curve = pd.concat(
            parts,
            ignore_index=True
        )

        curve = curve.drop_duplicates(
            subset=["time_days"]
        )

        curve = curve.sort_values(
            "time_days"
        )

        first_columns = [
            "source_id",
            "time_days",
            "g_magnitude",
            "variable_type",
            "subtype",
            "period_days"
        ]

        remaining = [
            column for column in curve.columns
            if column not in first_columns
        ]

        curve = curve[
            first_columns + remaining
        ]

        final[source_id] = curve

    return final



def get_completed_ids():

    completed = set()

    for path in CHECKPOINT_DIR.glob("source_*.csv"):

        source_id = path.stem.replace(
            "source_",
            "",
            1
        )

        completed.add(source_id)

    if not RETRY_NO_DATA:

        for path in NO_DATA_DIR.glob("source_*.json"):

            source_id = path.stem.replace(
                "source_",
                "",
                1
            )

            completed.add(source_id)

    return completed



def download_all(metadata):

    metadata_lookup = (
        metadata.set_index("source_id")
        .to_dict("index")
    )

    source_ids = metadata["source_id"].tolist()

    completed_ids = get_completed_ids()

    pending_ids = [
        sid for sid in source_ids
        if sid not in completed_ids
    ]

    print("\n========================================")
    print("RESUMABLE DOWNLOAD")
    print("========================================")

    print("Total eligible stars:", len(source_ids))
    print("Already completed:", len(completed_ids))
    print("Still to download:", len(pending_ids))

    failed_this_run = set()

    for start in range(
        0,
        len(pending_ids),
        BATCH_SIZE
    ):

        batch_number = start // BATCH_SIZE + 1

        batch_ids = pending_ids[
            start:start + BATCH_SIZE
        ]

        print(
            f"\n========== BATCH {batch_number} "
            f"({len(batch_ids)} stars) =========="
        )

        products, transport_failed = request_products(
            batch_ids
        )


        extracted = extract_products(
            products,
            batch_ids,
            metadata_lookup
        )


        for source_id, observations in extracted.items():

            save_source_checkpoint(
                source_id,
                observations
            )


        for source_id in batch_ids:

            if source_id in extracted:
                continue

            if source_id in transport_failed:

                failed_this_run.add(source_id)

                print(
                    "Will retry on the next program run:",
                    source_id
                )

                continue

            print(
                "Checking missing star individually:",
                source_id
            )

            single_products, single_failed = request_products(
                [source_id]
            )

            if source_id in single_failed:

                failed_this_run.add(source_id)

                continue

            single_extracted = extract_products(
                single_products,
                [source_id],
                metadata_lookup
            )

            if source_id in single_extracted:

                save_source_checkpoint(
                    source_id,
                    single_extracted[source_id]
                )

            else:

                mark_no_data(
                    source_id,
                    "No usable G-band epoch observations returned."
                )

                print(
                    "No usable observations:",
                    source_id
                )

        completed_count = len(get_completed_ids())

        print(
            f"\nOverall progress: "
            f"{completed_count}/{len(source_ids)}"
        )

        time.sleep(2)

    return failed_this_run



def assemble_final_dataset(metadata):

    print("\nRebuilding combined dataset...")

    checkpoint_files = sorted(
        CHECKPOINT_DIR.glob("source_*.csv")
    )

    parts = []

    for path in checkpoint_files:

        try:

            frame = pd.read_csv(
                path,
                dtype={"source_id": "string"}
            )

            if not frame.empty:
                parts.append(frame)

        except Exception as error:

            print(
                "Could not read checkpoint:",
                path,
                error
            )

    if parts:

        observations = pd.concat(
            parts,
            ignore_index=True
        )

        observations = observations.drop_duplicates(
            subset=[
                "source_id",
                "time_days"
            ]
        )

        observations = observations.sort_values(
            ["source_id", "time_days"]
        )

        atomic_save_csv(
            observations,
            FINAL_CSV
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

        atomic_save_csv(
            summary,
            SUMMARY_CSV
        )

        successful_ids = set(
            observations["source_id"].dropna()
        )

        print("\nTotal observations:", len(observations))

    else:

        successful_ids = set()

        print("No completed light curves yet.")

    no_data_ids = {
        path.stem.replace("source_", "", 1)
        for path in NO_DATA_DIR.glob("source_*.json")
    }

    status_rows = []

    for source_id in metadata["source_id"]:

        if source_id in successful_ids:
            status = "DOWNLOADED"

        elif source_id in no_data_ids:
            status = "NO_USABLE_DATA"

        else:
            status = "PENDING_OR_FAILED"

        status_rows.append({
            "source_id": source_id,
            "variable_type": "RR Lyrae",
            "subtype": metadata.loc[
                metadata["source_id"] == source_id,
                "subtype"
            ].iloc[0],
            "status": status
        })

    status_df = pd.DataFrame(status_rows)

    atomic_save_csv(
        status_df,
        STATUS_CSV
    )

    print("\n========== FINAL STATUS ==========")

    print(status_df["status"].value_counts())

    print("\nFiles available:")

    print(FINAL_CSV.resolve())
    print(SUMMARY_CSV.resolve())
    print(STATUS_CSV.resolve())
    print(CHECKPOINT_DIR.resolve())



def main():

    try:

        candidate_ids = load_candidates()

        metadata = load_subtype_metadata(
            candidate_ids
        )

        if metadata.empty:

            raise RuntimeError(
                "No confirmed RR Lyrae subtype records found."
            )


        metadata = (
            metadata.set_index("source_id")
            .reindex([
                sid for sid in candidate_ids
                if sid in set(metadata["source_id"])
            ])
            .reset_index()
        )

        metadata = metadata.dropna(
            subset=["source_id", "subtype"]
        )

        print("\nSubtype distribution:")

        print(
            metadata["subtype"].value_counts()
        )

        print(
            "\nEligible RR Lyrae:",
            len(metadata)
        )

        download_all(metadata)

    except KeyboardInterrupt:

        print("\n\nProgram interrupted by user.")

        print(
            "Your completed source checkpoints have been preserved."
        )

    finally:


        if METADATA_CACHE.exists():

            try:

                metadata = pd.read_csv(
                    METADATA_CACHE,
                    dtype={"source_id": "string"}
                )

                if not metadata.empty:

                    metadata = metadata[
                        metadata["subtype"].isin(
                            VALID_SUBTYPES
                        )
                    ]

                    assemble_final_dataset(metadata)

            except Exception as error:

                print(
                    "Could not rebuild final dataset:",
                    error
                )


if __name__ == "__main__":
    main()
