
from astroquery.gaia import Gaia
import pandas as pd


variable_class = "RR"

query = f"""
SELECT TOP 1000
    gs.source_id,
    gs.ra,
    gs.dec,
    gs.pmra,
    gs.pmdec,
    v.best_class_name,
    v.best_class_score

FROM gaiadr3.gaia_source AS gs

JOIN gaiadr3.vari_classifier_result AS v
    ON gs.source_id = v.source_id

WHERE v.classifier_name = 'n_transits:5+'
AND v.best_class_name = '{variable_class}'

ORDER BY v.best_class_score DESC
"""

print("Submitting Gaia query...")

job = Gaia.launch_job_async(query)

results = job.get_results()

print("Number of stars retrieved:", len(results))

df = results.to_pandas()

df.to_csv(
    "gaia_RR_candidates.csv",
    index=False
)

print("Saved gaia_RR_candidates.csv")
print(df.head())
