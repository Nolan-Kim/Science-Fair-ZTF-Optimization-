import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis


def extract_features(df):

    results = []

    for source_id, star in df.groupby("source_id"):

        mag = star["g_magnitude"].to_numpy()
        time = star["time_days"].to_numpy()
        period = star["period_days"].iloc[0]

        if len(mag) < 10:
            continue

        features = {
            "source_id": source_id,

            #original classification labels
            "variable_type": star["variable_type"].iloc[0],
            "rr_subtype": star["rr_subtype"].iloc[0],

            #published period
            "period_days": period,

            #magnitude statistics
            "mean_magnitude": np.mean(mag),
            "std_magnitude": np.std(mag),
            "median_magnitude": np.median(mag),
            "amplitude": np.percentile(mag, 95) -
                         np.percentile(mag, 5),
            "skewness": skew(mag),
            "kurtosis": kurtosis(mag),

            #time-series information
            "observation_count": len(mag),
            "time_baseline": np.max(time) - np.min(time),
        }

        #phase-folded measurements
        phase = ((time - time[0]) / period) % 1

        bins = np.linspace(0, 1, 11)

        bin_means = [
            np.mean(mag[(phase >= bins[i]) &
                        (phase < bins[i + 1])])
            for i in range(10)
            if np.any((phase >= bins[i]) &
                      (phase < bins[i + 1]))
        ]

        features["phase_bin_std"] = np.std(bin_means)
        features["phase_bin_range"] = (
            np.max(bin_means) - np.min(bin_means)
        )

        results.append(features)

    return pd.DataFrame(results)


if __name__ == "__main__":

    df = pd.read_csv("data/variable_stars.csv")

    features = extract_features(df)

    features.to_csv("data/processed_features.csv", index=False)

    print(features.head())
    print(f"\nTotal stars: {len(features)}")