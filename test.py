
import s3fs
import lsdb
import pandas as pd
import pyarrow
import astropy
import matplotlib.pyplot as plt

from dask.distributed import Client


object_ids = [
    686103400034440,
    686103400106565
]



ztf_bucket = "ipac-irsa-ztf"

ztf_lc_hats_prefix = "ztf/enhanced/dr24/lc/hats"

ztf_lc_columns = [
    "objectid",
    "objra",
    "objdec",
    "filterid",
    "nepochs",
    "lightcurve"
]

ztf_lc_catalog = lsdb.open_catalog(
    f"s3://{ztf_bucket}/{ztf_lc_hats_prefix}",
    columns=ztf_lc_columns
)


ztf_lcs_by_id = ztf_lc_catalog.id_search(
    values={"objectid": object_ids}
)



with Client(
    processes=False,
    n_workers=1,
    threads_per_worker=2,
    memory_limit=None
) as client:

    ztf_lcs_by_id_df = ztf_lcs_by_id.compute()


all_measurements = []

for _, row in ztf_lcs_by_id_df.iterrows():

    object_id = row["objectid"]
    ra = row["objra"]
    dec = row["objdec"]
    filter_id = row["filterid"]

    lightcurve = row["lightcurve"]

    lc_df = pd.DataFrame(lightcurve)


    lc_df["objectid"] = object_id
    lc_df["ra"] = ra
    lc_df["dec"] = dec


    lc_df["filterid"] = filter_id

    all_measurements.append(lc_df)

if len(all_measurements) > 0:
    magnitudes_df = pd.concat(
        all_measurements,
        ignore_index=True
    )
else:
    magnitudes_df = pd.DataFrame()

if len(all_measurements) > 0:

    magnitudes_df = pd.concat(
        all_measurements,
        ignore_index=True
    )

else:

    magnitudes_df = pd.DataFrame()
print("Available columns:")
print(magnitudes_df.columns.tolist())

magnitudes_df["filter"] = magnitudes_df["filterid"].map({
    1: "g",
    2: "r",
    3: "i"
})


magnitudes_df = magnitudes_df[
    magnitudes_df["catflags"] == 0
]


magnitudes_df = magnitudes_df.sort_values(
    by=["objectid", "hmjd"]
)


magnitudes_df = magnitudes_df[
    [
        "objectid",
        "ra",
        "dec",
        "hmjd",
        "mag",
        "magerr",
        "filterid",
        "filter",
        "clrcoeff",
        "catflags"
    ]
]


magnitudes_df.to_csv(
    "ztf_light_curves.csv",
    index=False
)


print("Number of individual measurements:")
print(len(magnitudes_df))

print("\nNumber of objects retrieved:")
print(magnitudes_df["objectid"].nunique())

print("\nNumber of measurements in each filter:")
print(magnitudes_df["filter"].value_counts())

print("\nFirst 20 measurements:")
print(magnitudes_df.head(20))


for object_id in magnitudes_df["objectid"].unique():

    object_data = magnitudes_df[
        magnitudes_df["objectid"] == object_id
    ]

    plt.figure(figsize=(12, 6))

    for filter_name in ["g", "r", "i"]:

        filter_data = object_data[
            object_data["filter"] == filter_name
        ]

        if len(filter_data) > 0:

            plt.errorbar(
                filter_data["hmjd"],
                filter_data["mag"],
                yerr=filter_data["magerr"],
                fmt=".",
                markersize=3,
                capsize=2,
                label=filter_name
            )

    plt.gca().invert_yaxis()

    plt.xlabel("Time (HMJD)")
    plt.ylabel("Magnitude")

    plt.title(f"ZTF Light Curve — Object {object_id}")

    plt.legend(title="ZTF Filter")

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f"ztf_lightcurve_{object_id}.png",
        dpi=300
    )

    plt.show()

print("\nDone")