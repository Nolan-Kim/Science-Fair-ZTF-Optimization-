import numpy as np
import pandas as pd

from astropy.timeseries import LombScargle
from scipy.stats import skew, kurtosis


MIN_G_OBSERVATIONS = 5
MIN_PERIOD_DAYS = 0.1
MAX_PERIOD_DAYS = 2000.0
HARMONICS = 5
SAMPLES_PER_PEAK = 10

BANDS = ["g", "bp", "rp"]


def numeric_values(group, column):
    if column not in group.columns:
        return np.array([], dtype=float)

    values = pd.to_numeric(group[column], errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)


def summarize_band(group, band):
    time_column = f"{band}_obs_time"
    mag_column = f"{band}_mag"
    flux_column = f"{band}_flux"
    error_column = f"{band}_flux_error"
    snr_column = f"{band}_flux_over_error"

    times = numeric_values(group, time_column)
    magnitudes = numeric_values(group, mag_column)
    fluxes = numeric_values(group, flux_column)
    errors = numeric_values(group, error_column)
    snr = numeric_values(group, snr_column)

    valid = (
        pd.to_numeric(group.get(time_column, pd.Series(dtype=float)), errors="coerce").notna()
        & pd.to_numeric(group.get(mag_column, pd.Series(dtype=float)), errors="coerce").notna()
    )

    if time_column not in group.columns or mag_column not in group.columns:
        valid = pd.Series(False, index=group.index)

    valid_times = pd.to_numeric(
        group.loc[valid, time_column], errors="coerce"
    ).to_numpy(dtype=float)

    valid_magnitudes = pd.to_numeric(
        group.loc[valid, mag_column], errors="coerce"
    ).to_numpy(dtype=float)

    if len(valid_times) > 0:
        order = np.argsort(valid_times)
        valid_times = valid_times[order]
        valid_magnitudes = valid_magnitudes[order]

    prefix = band

    result = {
        f"{prefix}_mean": np.nan,
        f"{prefix}_median": np.nan,
        f"{prefix}_std": np.nan,
        f"{prefix}_min": np.nan,
        f"{prefix}_max": np.nan,
        f"{prefix}_amplitude": np.nan,
        f"{prefix}_robust_amplitude": np.nan,
        f"{prefix}_skewness": np.nan,
        f"{prefix}_kurtosis": np.nan,
        f"{prefix}_n_observations": len(valid_magnitudes),
        f"{prefix}_time_baseline": np.nan,
        f"{prefix}_median_time_gap": np.nan,
        f"{prefix}_linear_trend": np.nan,
        f"{prefix}_flux_mean": np.nan,
        f"{prefix}_flux_std": np.nan,
        f"{prefix}_flux_error_mean": np.nan,
        f"{prefix}_snr_mean": np.nan,
    }

    if len(valid_magnitudes) > 0:
        result.update({
            f"{prefix}_mean": np.mean(valid_magnitudes),
            f"{prefix}_median": np.median(valid_magnitudes),
            f"{prefix}_min": np.min(valid_magnitudes),
            f"{prefix}_max": np.max(valid_magnitudes),
            f"{prefix}_amplitude": np.ptp(valid_magnitudes),
            f"{prefix}_robust_amplitude": (
                np.percentile(valid_magnitudes, 95)
                - np.percentile(valid_magnitudes, 5)
            ),
        })

    if len(valid_magnitudes) > 1:
        result[f"{prefix}_std"] = np.std(valid_magnitudes, ddof=1)

        if np.std(valid_magnitudes) > 0:
            result[f"{prefix}_skewness"] = skew(valid_magnitudes)
            result[f"{prefix}_kurtosis"] = kurtosis(valid_magnitudes)

        baseline = valid_times[-1] - valid_times[0]
        result[f"{prefix}_time_baseline"] = baseline

        gaps = np.diff(valid_times)
        if len(gaps) > 0:
            result[f"{prefix}_median_time_gap"] = np.median(gaps)

        if baseline > 0:
            result[f"{prefix}_linear_trend"] = np.polyfit(
                valid_times - valid_times[0],
                valid_magnitudes,
                1
            )[0]

    if len(fluxes) > 0:
        result[f"{prefix}_flux_mean"] = np.mean(fluxes)

    if len(fluxes) > 1:
        result[f"{prefix}_flux_std"] = np.std(fluxes, ddof=1)

    if len(errors) > 0:
        result[f"{prefix}_flux_error_mean"] = np.mean(errors)

    if len(snr) > 0:
        result[f"{prefix}_snr_mean"] = np.mean(snr)

    return result


def estimate_period(times, magnitudes):
    result = {
        "period_days": np.nan,
        "periodogram_power": np.nan,
        "period_peak_ratio": np.nan,
        "period_resolution_days": np.nan,
        "period_quality": 0,
    }

    valid = np.isfinite(times) & np.isfinite(magnitudes)
    times = times[valid]
    magnitudes = magnitudes[valid]

    if len(times) < MIN_G_OBSERVATIONS:
        return result

    order = np.argsort(times)
    times = times[order]
    magnitudes = magnitudes[order]

    baseline = times[-1] - times[0]

    if baseline <= 0 or np.std(magnitudes) == 0:
        return result

    minimum_frequency = 1.0 / min(MAX_PERIOD_DAYS, baseline)
    maximum_frequency = 1.0 / MIN_PERIOD_DAYS

    if minimum_frequency >= maximum_frequency:
        return result

    try:
        model = LombScargle(
            times,
            magnitudes,
            fit_mean=True,
            center_data=True
        )

        frequencies, powers = model.autopower(
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            samples_per_peak=SAMPLES_PER_PEAK,
            normalization="standard"
        )

        if len(powers) == 0 or not np.all(np.isfinite(powers)):
            return result

        peak_index = int(np.argmax(powers))
        best_frequency = frequencies[peak_index]
        best_power = powers[peak_index]

        if best_frequency <= 0:
            return result

        period = 1.0 / best_frequency

        resolution = period ** 2 / baseline

        exclusion_width = 1.0 / baseline
        alternative_mask = (
            np.abs(frequencies - best_frequency) > exclusion_width
        )

        if np.any(alternative_mask):
            second_power = np.max(powers[alternative_mask])
            peak_ratio = (
                best_power / second_power
                if second_power > 0 else np.nan
            )
        else:
            peak_ratio = np.nan

        result.update({
            "period_days": period,
            "periodogram_power": best_power,
            "period_peak_ratio": peak_ratio,
            "period_resolution_days": resolution,
            "period_quality": int(
                best_power >= 0.5
                and np.isfinite(peak_ratio)
                and peak_ratio >= 1.2
            ),
        })

    except (ValueError, FloatingPointError, ZeroDivisionError):
        pass

    return result


def calculate_fourier_features(times, magnitudes, period):
    result = {
        "fourier_mean": np.nan,
        "fourier_amplitude": np.nan,
        "fourier_fit_residual": np.nan,
        "fourier_r21": np.nan,
        "fourier_r31": np.nan,
        "fourier_phi21": np.nan,
        "fourier_phi31": np.nan,
    }

    for harmonic in range(1, HARMONICS + 1):
        result[f"fourier_a{harmonic}"] = np.nan
        result[f"fourier_b{harmonic}"] = np.nan
        result[f"fourier_amp{harmonic}"] = np.nan

    if not np.isfinite(period) or period <= 0:
        return result

    valid = np.isfinite(times) & np.isfinite(magnitudes)
    times = times[valid]
    magnitudes = magnitudes[valid]

    if len(times) < max(MIN_G_OBSERVATIONS, 2 * HARMONICS + 2):
        return result

    phase = np.mod((times - times.min()) / period, 1.0)

    columns = [np.ones(len(phase))]

    for harmonic in range(1, HARMONICS + 1):
        angle = 2 * np.pi * harmonic * phase
        columns.append(np.cos(angle))
        columns.append(np.sin(angle))

    design = np.column_stack(columns)

    try:
        coefficients, _, rank, _ = np.linalg.lstsq(
            design,
            magnitudes,
            rcond=None
        )

        if rank < design.shape[1]:
            return result

        fitted = design @ coefficients
        amplitudes = []

        result["fourier_mean"] = coefficients[0]
        result["fourier_amplitude"] = np.ptp(fitted)
        result["fourier_fit_residual"] = np.sqrt(
            np.mean((magnitudes - fitted) ** 2)
        )

        phases = []

        for harmonic in range(1, HARMONICS + 1):
            a = coefficients[2 * harmonic - 1]
            b = coefficients[2 * harmonic]

            amplitude = np.sqrt(a ** 2 + b ** 2)
            phase_angle = np.arctan2(b, a)

            amplitudes.append(amplitude)
            phases.append(phase_angle)

            result[f"fourier_a{harmonic}"] = a
            result[f"fourier_b{harmonic}"] = b
            result[f"fourier_amp{harmonic}"] = amplitude

        if amplitudes[0] > 0:
            result["fourier_r21"] = amplitudes[1] / amplitudes[0]
            result["fourier_r31"] = amplitudes[2] / amplitudes[0]

            result["fourier_phi21"] = (
                phases[1] - 2 * phases[0]
            ) % (2 * np.pi)

            result["fourier_phi31"] = (
                phases[2] - 3 * phases[0]
            ) % (2 * np.pi)

    except (ValueError, np.linalg.LinAlgError):
        pass

    return result


def extract_star_features(group):
    source_id = str(group["source_id"].iloc[0]).strip()

    result = {
        "source_id": source_id,
    }

    for band in BANDS:
        result.update(summarize_band(group, band))

    g_n_obs = numeric_values(group, "g_n_obs")

    result["g_n_obs_mean"] = (
        np.mean(g_n_obs) if len(g_n_obs) else np.nan
    )
    result["g_n_obs_std"] = (
        np.std(g_n_obs, ddof=1) if len(g_n_obs) > 1 else np.nan
    )

    times = numeric_values(group, "g_obs_time")
    magnitudes = numeric_values(group, "g_mag")

    valid = (
        pd.to_numeric(group["g_obs_time"], errors="coerce").notna()
        & pd.to_numeric(group["g_mag"], errors="coerce").notna()
    )

    times = pd.to_numeric(
        group.loc[valid, "g_obs_time"], errors="coerce"
    ).to_numpy(dtype=float)

    magnitudes = pd.to_numeric(
        group.loc[valid, "g_mag"], errors="coerce"
    ).to_numpy(dtype=float)

    period_features = estimate_period(times, magnitudes)
    result.update(period_features)

    fourier_features = calculate_fourier_features(
        times,
        magnitudes,
        period_features["period_days"]
    )

    result.update(fourier_features)

    return result


def build_feature_table(data):
    required_columns = {
        "source_id",
        "g_obs_time",
        "g_mag",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = data.copy()

    data["source_id"] = data["source_id"].astype("string").str.strip()

    data = data.dropna(subset=["source_id"])

    data = data.replace([np.inf, -np.inf], np.nan)

    features = []

    for _, group in data.groupby("source_id", sort=False):
        features.append(extract_star_features(group))

    return pd.DataFrame(features)