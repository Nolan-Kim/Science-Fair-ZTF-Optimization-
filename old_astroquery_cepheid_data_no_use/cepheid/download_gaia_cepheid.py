import os
import tempfile
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd

#fix temp files and onedriveissues
PROJECT_DIR = Path(__file__).resolve().parent
TEMP_DIR = PROJECT_DIR / "gaia_temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)

from astroquery.gaia import Gaia


#NOTE: input CSV must contain a column named source_id.
INPUT_CANDIDATES = [
    PROJECT_DIR / "gaia_dr4_cepheid" / "cepheid_metadata.csv",
    PROJECT_DIR / "gaia_cepheids.csv",
    PROJECT_DIR / "gaia_cepheid.csv",
    PROJECT_DIR / "gaia_Cepheid_candidates.csv",
    PROJECT_DIR / "cepheid_candidates.csv",
    PROJECT_DIR / "O-result.csv",
]

INPUT_CSV = next((path for path in INPUT_CANDIDATES if path.exists()), None)

OUTPUT_DIR = PROJECT_DIR / "gaia_cepheid_download_standardized"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#NOTE: change batch size if needed
BATCH_SIZE = 1
METADATA_BATCH_SIZE = 100
MAX_RETRIES = 4
MAX_STARS = 1000

OUTPUT_CSV = OUTPUT_DIR / "cepheid_G_epoch_observations.csv"
METADATA_CSV = OUTPUT_DIR / "cepheid_metadata_with_subtypes.csv"
SUMMARY_CSV = OUTPUT_DIR / "cepheid_summary.csv"
FAILED_CSV = OUTPUT_DIR / "failed_source_ids.csv"
MISSING_SUBTYPE_CSV = OUTPUT_DIR / "missing_subtype_metadata.csv"

VALID_SUBTYPES = {"DCEP", "ACEP", "BL_HER", "W_VIR", "RV_TAU"}

OUTPUT_COLUMNS = [
    "source_id",
    "time_days",
    "g_magnitude",
    "variable_type",
    "subtype",
    "period_days",
    "g_flux",
    "g_flux_error",
    "g_flux_over_error",
    "g_n_obs",
]


def normalize_id(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    #Gaia sources are integers
    if value.endswith(".0"):
        value = value[:-2]
    return value or None


def find_column(columns, possible_names):
    lookup = {str(column).lower(): column for column in columns}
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
    numbers = re.findall(r"(?<!\d)\d{15,20}(?!\d)", str(filename))
    return numbers[-1] if numbers else None


def load_gaia_candidates():
    if INPUT_CSV is None:
        raise FileNotFoundError(
            "Could not find your candidate CSV. Put gaia_cepheids.csv "
            "in the same folder as this script."
        )

    print("Reading candidate IDs from:", INPUT_CSV)
    gaia = pd.read_csv(INPUT_CSV, dtype={"source_id": "string"})
    gaia.columns = [str(column).strip().lower() for column in gaia.columns]

    if "source_id" not in gaia.columns:
        raise ValueError(
            "Your CSV needs a source_id column. "
            f"Available columns: {gaia.columns.tolist()}"
        )

    gaia["source_id"] = gaia["source_id"].apply(normalize_id)
    gaia = gaia.dropna(subset=["source_id"]).drop_duplicates("source_id")
    gaia = gaia.head(MAX_STARS).copy()
    print("Unique Gaia candidate IDs:", len(gaia))
    return gaia


def query_subtype_metadata(source_ids):
    all_results = []
    print("\nRetrieving Cepheid subtype classifications...")

    for start in range(0, len(source_ids), METADATA_BATCH_SIZE):
        batch = source_ids[start:start + METADATA_BATCH_SIZE]
        id_list = ",".join(batch)
        query = f"""
            SELECT source_id, pf, type_best_classification,
                   type2_best_sub_classification
            FROM gaiadr4.vari_cepheid
            WHERE source_id IN ({id_list})
        """

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                job = Gaia.launch_job_async(
                    query, dump_to_file=False, verbose=False
                )
                results = job.get_results().to_pandas()
                if not results.empty:
                    all_results.append(results)
                print(
                    f"Metadata batch {start // METADATA_BATCH_SIZE + 1} "
                    f"complete ({len(results)} records)."
                )
                break
            except Exception as error:
                print(f"Metadata query attempt {attempt}/{MAX_RETRIES} failed: {error}")
                if attempt == MAX_RETRIES:
                    raise
                time.sleep(15 * attempt)

    if not all_results:
        raise RuntimeError(
            "No matching records were returned from gaiadr4.vari_cepheid. "
            "Check that the input IDs belong to this Gaia table and that "
            "the table/column names are available in the selected release."
        )

    metadata = pd.concat(all_results, ignore_index=True)
    metadata.columns = [str(column).lower() for column in metadata.columns]
    metadata["source_id"] = metadata["source_id"].apply(normalize_id)

    for column in ["type_best_classification", "type2_best_sub_classification"]:
        metadata[column] = metadata[column].astype("string").str.strip().str.upper()

    metadata["subtype"] = metadata["type_best_classification"]
    is_type_ii = metadata["type_best_classification"].eq("T2CEP")
    metadata.loc[is_type_ii, "subtype"] = metadata.loc[
        is_type_ii, "type2_best_sub_classification"
    ]

    metadata["period_days"] = pd.to_numeric(metadata["pf"], errors="coerce")
    metadata["variable_type"] = "Cepheid"
    metadata = metadata[metadata["subtype"].isin(VALID_SUBTYPES)].copy()
    metadata = metadata.drop_duplicates("source_id")

    return metadata[
        ["source_id", "variable_type", "subtype", "period_days"]
    ]


def download_one(source_id):
    """Download one source at a time, retrying transient server failures."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"Requesting source_id {source_id} (attempt {attempt}/{MAX_RETRIES})")
            products = Gaia.load_data(
                ids=[int(source_id)],
                data_release="Gaia DR4",
                data_structure="DATAMODEL_STANDARD",
                retrieval_type="EPOCH_PHOTOMETRY",
                linking_parameter="SOURCE_ID",
                valid_data=True,
                format="votable",
                dump_to_file=False,
                verbose=False,
            )
            return products
        except Exception as error:
            print(f"Gaia download failed for {source_id}: {error}")
            if attempt < MAX_RETRIES:
                wait = 30 * (2 ** (attempt - 1))
                print(f"Retrying in {wait} seconds...")
                time.sleep(wait)

    print("Giving up on this source for now:", source_id)
    return {}


def extract_products(products, requested_id, metadata_lookup):
    extracted = []

    for filename, tables in products.items():
        if not isinstance(tables, (list, tuple)):
            tables = [tables]

        filename_id = extract_source_id(filename)

        for table in tables:
            frame = table_to_dataframe(table)
            if frame.empty:
                continue

            frame.columns = [str(column).lower() for column in frame.columns]
            time_col = find_column(frame.columns, ["g_obs_time", "g_transit_time"])
            mag_col = find_column(frame.columns, ["g_mag", "g_transit_mag"])

            if time_col is None or mag_col is None:
                raise ValueError(
                    "Could not identify Gaia G-band time/magnitude columns. "
                    f"Available columns: {frame.columns.tolist()}"
                )

            source_col = find_column(frame.columns, ["source_id"])
            if source_col is not None:
                frame["_source_id"] = frame[source_col].apply(normalize_id)
            elif filename_id is not None:
                frame["_source_id"] = filename_id
            else:
                frame["_source_id"] = requested_id

            optional_columns = {
                "g_flux": "g_flux",
                "g_flux_error": "g_flux_error",
                "g_flux_over_error": "g_flux_over_error",
                "g_n_obs": "g_n_obs",
            }

            for source_id, star in frame.groupby("_source_id"):
                source_id = normalize_id(source_id)
                if source_id not in metadata_lookup:
                    continue

                star_metadata = metadata_lookup[source_id]
                observations = pd.DataFrame({
                    "source_id": source_id,
                    "time_days": pd.to_numeric(star[time_col], errors="coerce").to_numpy(),
                    "g_magnitude": pd.to_numeric(star[mag_col], errors="coerce").to_numpy(),
                })

                for original, output in optional_columns.items():
                    if original in star.columns:
                        observations[output] = pd.to_numeric(
                            star[original], errors="coerce"
                        ).to_numpy()

                observations["variable_type"] = "Cepheid"
                observations["subtype"] = star_metadata["subtype"]
                observations["period_days"] = star_metadata["period_days"]
                observations = observations.replace([np.inf, -np.inf], np.nan)
                observations = observations.dropna(
                    subset=["time_days", "g_magnitude"]
                )

                if not observations.empty:
                    observations = observations.sort_values("time_days")
                    for column in OUTPUT_COLUMNS:
                        if column not in observations.columns:
                            observations[column] = np.nan
                    extracted.append(observations[OUTPUT_COLUMNS])

    if not extracted:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.concat(extracted, ignore_index=True)[OUTPUT_COLUMNS]


def save_checkpoint(data):
    if data.empty:
        return

    for column in OUTPUT_COLUMNS:
        if column not in data.columns:
            data[column] = np.nan
    data = data[OUTPUT_COLUMNS]

    #rewrite an older checkpoint with the standardized ten-column layout.
    if OUTPUT_CSV.exists():
        existing = pd.read_csv(OUTPUT_CSV, dtype={"source_id": "string"})
        for column in OUTPUT_COLUMNS:
            if column not in existing.columns:
                existing[column] = np.nan
        existing = existing[OUTPUT_COLUMNS]
        existing.to_csv(OUTPUT_CSV, index=False)
        write_header = False
    else:
        write_header = True

    data.to_csv(
        OUTPUT_CSV, mode="a", header=write_header, index=False
    )


def main():
    gaia = load_gaia_candidates()
    input_ids = gaia["source_id"].tolist()

    metadata = query_subtype_metadata(input_ids)
    missing = gaia[~gaia["source_id"].isin(metadata["source_id"])]
    if not missing.empty:
        missing.to_csv(MISSING_SUBTYPE_CSV, index=False)
        print("Candidates without a supported subtype:", len(missing))

    metadata.to_csv(METADATA_CSV, index=False)
    print("\nCepheid subtype distribution:")
    print(metadata["subtype"].value_counts())
    print("Candidates with supported Cepheid subtype:", len(metadata))

    metadata_lookup = metadata.set_index("source_id").to_dict("index")
    source_ids = metadata["source_id"].tolist()

    completed_ids = set()
    if OUTPUT_CSV.exists():
        try:
            existing = pd.read_csv(
                OUTPUT_CSV, usecols=["source_id"], dtype={"source_id": "string"}
            )
            completed_ids = set(existing["source_id"].dropna().map(normalize_id))
        except Exception as error:
            raise RuntimeError(
                f"Could not read existing checkpoint {OUTPUT_CSV}. "
                "Back it up before changing or deleting it."
            ) from error

    print("\nPreviously completed stars:", len(completed_ids))
    remaining_ids = [sid for sid in source_ids if sid not in completed_ids]
    print("Stars remaining to download:", len(remaining_ids))
    print("Temporary download directory:", TEMP_DIR)

    for index, source_id in enumerate(remaining_ids, start=1):
        print(f"\nstar {index}/{len(remaining_ids)}")
        products = download_one(source_id)

        if not products:
            continue

        print("DataLink products received:", len(products))
        observations = extract_products(products, source_id, metadata_lookup)

        if observations.empty:
            print("No usable G-band observations for:", source_id)
        else:
            save_checkpoint(observations)
            print(
                "Saved", len(observations), "observations for",
                observations["source_id"].nunique(), "star(s)."
            )

        #gaia archive hates getting spammed with requests idk
        time.sleep(3)

    if not OUTPUT_CSV.exists():
        raise RuntimeError(
            "No light curves were saved. Check the Gaia DataLink errors above."
        )

    observations = pd.read_csv(OUTPUT_CSV, dtype={"source_id": "string"})
    for column in OUTPUT_COLUMNS:
        if column not in observations.columns:
            observations[column] = np.nan
    observations = observations[OUTPUT_COLUMNS]
    observations = observations.drop_duplicates(
        subset=["source_id", "time_days"]
    )
    observations.to_csv(OUTPUT_CSV, index=False)

    summary = (
        observations.groupby(
            ["source_id", "variable_type", "subtype", "period_days"],
            dropna=False,
        )
        .agg(
            n_observations=("g_magnitude", "count"),
            first_observation=("time_days", "min"),
            last_observation=("time_days", "max"),
        )
        .reset_index()
    )
    summary.to_csv(SUMMARY_CSV, index=False)

    successful_ids = set(observations["source_id"].dropna().map(normalize_id))
    no_curve_ids = [sid for sid in source_ids if sid not in successful_ids]
    pd.DataFrame({"source_id": sorted(set(no_curve_ids))}).to_csv(
        FAILED_CSV, index=False
    )

    print("\n cepheid download status")
    print("Gaia candidate IDs:", len(input_ids))
    print("Candidates with supported subtype:", len(metadata))
    print("Stars with usable light curves:", len(successful_ids))
    print("Stars without usable light curves:", len(no_curve_ids))
    print("Total observations:", len(observations))
    print("\nSaved files:")
    print(OUTPUT_CSV.resolve())
    print(METADATA_CSV.resolve())
    print(SUMMARY_CSV.resolve())
    print(FAILED_CSV.resolve())
    print(MISSING_SUBTYPE_CSV.resolve())


if __name__ == "__main__":
    main()