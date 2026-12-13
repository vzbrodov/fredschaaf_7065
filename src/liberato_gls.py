"""Weighted sinusoid search and Monte Carlo tests for Gaia AL residuals."""


import numpy as np
import pandas as pd


def transit_table(ccd: pd.DataFrame) -> pd.DataFrame:
    """Apply equations (2)-(3) of Liberato et al. (2026) in Gaia AL."""
    rows = []
    for transit_id, all_ccd in ccd.groupby("transit_id", sort=False):
        good = all_ccd[all_ccd["good_for_analysis"].astype(bool)]
        if good.empty:
            continue
        sigma = good["sigma_al_random_mas"].to_numpy(float)
        residual = good["residual_al_mas"].to_numpy(float)
        valid = np.isfinite(sigma) & (sigma > 0) & np.isfinite(residual)
        if not np.any(valid):
            continue
        sigma, residual = sigma[valid], residual[valid]
        weights = sigma ** -2
        rows.append(
            {
                "transit_id": int(transit_id),
                # The published time0/time1 are the central CCD epochs, even
                # when that CCD has a rejected astrometric solution.
                "epoch_tcb": float(all_ccd["epoch"].median()),
                "n_good_ccd": int(len(residual)),
                "al_weighted_mas": float(np.dot(weights, residual) / weights.sum()),
                "al_formal_sigma_mas": float(weights.sum() ** -0.5),
                "al_simple_mean_mas": float(residual.mean()),
                "al_empirical_sigma_mas": float(np.std(residual, ddof=1))
                if len(residual) > 1 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("epoch_tcb").reset_index(drop=True)


class ResidualizedGLS:
    """Vectorised weighted GLSP after projecting out a linear base model."""

    def __init__(
        self,
        time: np.ndarray,
        sigma: np.ndarray,
        frequency: np.ndarray,
        base: np.ndarray | None = None,
    ) -> None:
        self.time = np.asarray(time, float)
        self.sigma = np.asarray(sigma, float)
        self.frequency = np.asarray(frequency, float)
        if base is None:
            base = np.ones((len(self.time), 1), float)
        base = np.asarray(base, float)
        if base.ndim == 1:
            base = base[:, None]
        white_base = base / self.sigma[:, None]
        self.base_q, _ = np.linalg.qr(white_base, mode="reduced")
        inv_sigma = 1.0 / self.sigma
        phase = 2.0 * np.pi * self.frequency[:, None] * (
            self.time - self.time.mean()
        )[None, :]
        cosine = np.cos(phase) * inv_sigma[None, :]
        sine = np.sin(phase) * inv_sigma[None, :]
        cosine -= (cosine @ self.base_q) @ self.base_q.T
        sine -= (sine @ self.base_q) @ self.base_q.T
        self.cosine = cosine
        self.sine = sine
        self.gcc = np.einsum("ij,ij->i", cosine, cosine)
        self.gss = np.einsum("ij,ij->i", sine, sine)
        self.gcs = np.einsum("ij,ij->i", cosine, sine)
        self.det = self.gcc * self.gss - self.gcs**2
        if not np.all(self.det > 0):
            raise ValueError("Singular GLSP design on the supplied frequency grid")

    def power(self, values: np.ndarray) -> np.ndarray:
        y = np.asarray(values, float)
        one_series = y.ndim == 1
        if one_series:
            y = y[:, None]
        white = y / self.sigma[:, None]
        white -= self.base_q @ (self.base_q.T @ white)
        bc = self.cosine @ white
        bs = self.sine @ white
        explained = (
            self.gss[:, None] * bc**2
            - 2.0 * self.gcs[:, None] * bc * bs
            + self.gcc[:, None] * bs**2
        ) / self.det[:, None]
        null_chi2 = np.einsum("ij,ij->j", white, white)
        power = np.divide(
            explained,
            null_chi2[None, :],
            out=np.zeros_like(explained),
            where=null_chi2[None, :] > 0,
        )
        power = np.clip(power, 0.0, 1.0)
        return power[:, 0] if one_series else power


def wls_fit(
    time: np.ndarray,
    values: np.ndarray,
    sigma: np.ndarray,
    frequency: float,
    *,
    trend: bool = False,
) -> dict[str, float]:
    """Fit constant (+ linear trend) + sinusoid at one frequency."""
    centered = time - np.mean(time)
    columns = [np.ones(len(time))]
    if trend:
        columns.append(centered)
    phase = 2.0 * np.pi * frequency * centered
    columns.extend((np.cos(phase), np.sin(phase)))
    design = np.column_stack(columns)
    coefficients = np.linalg.lstsq(
        design / sigma[:, None], values / sigma, rcond=None
    )[0]
    offset = float(coefficients[0])
    slope = float(coefficients[1]) if trend else 0.0
    cosine_index = 2 if trend else 1
    amplitude = float(np.hypot(coefficients[cosine_index], coefficients[cosine_index + 1]))
    phase_angle = float(np.arctan2(-coefficients[cosine_index + 1], coefficients[cosine_index]))
    fitted = design @ coefficients
    chi2_value = float(np.sum(((values - fitted) / sigma) ** 2))
    return {
        "offset_mas": offset,
        "linear_slope_mas_per_day": slope,
        "amplitude_mas": amplitude,
        "phase_rad": phase_angle,
        "chi2": chi2_value,
    }


def frequency_grid(time: np.ndarray, points: int) -> np.ndarray:
    span = float(np.ptp(time))
    if span <= 0:
        raise ValueError("A window must span a non-zero time interval")
    # Liberato et al.: periods from 3 hours to three times the WO duration.
    return np.linspace(1.0 / (3.0 * span), 8.0, points)


def exact_order_quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.sort(np.asarray(values, float))
    n = len(values)
    def at(fraction: float) -> float:
        return float(values[min(n - 1, int(np.floor(fraction * n)))])
    return {"q2_5": at(0.025), "q50": at(0.5), "q97_5": at(0.975)}


def mc_max_power(
    scan: ResidualizedGLS,
    sigma_generation: np.ndarray,
    trials: int,
    rng: np.random.Generator,
    *,
    batch_size: int = 128,
    add_laplace_offset: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return max GLSP powers and corresponding grid indices for MC series."""
    max_power = np.empty(trials, float)
    best_index = np.empty(trials, int)
    for start in range(0, trials, batch_size):
        size = min(batch_size, trials - start)
        noise = rng.normal(size=(len(scan.time), size)) * sigma_generation[:, None]
        if add_laplace_offset:
            offset = rng.laplace(0.02, 0.19, size=size)
            noise += offset[None, :]
        powers = scan.power(noise)
        index = np.argmax(powers, axis=0)
        max_power[start : start + size] = powers[index, np.arange(size)]
        best_index[start : start + size] = index
    return max_power, best_index


def h0_p_value(
    scan: ResidualizedGLS,
    observed_power: float,
    sigma: np.ndarray,
    trials: int,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    max_power, _ = mc_max_power(scan, sigma, trials, rng)
    exceedances = int(np.count_nonzero(max_power >= observed_power))
    return {
        "trials": int(trials),
        "exceedances": exceedances,
        "p_value_fraction": float(exceedances / trials),
        "p_value_add_one": float((exceedances + 1) / (trials + 1)),
    }


def h1_quality_factor(
    scan: ResidualizedGLS,
    time: np.ndarray,
    sigma: np.ndarray,
    frequency_hat: float,
    amplitude_hat: float,
    trials: int,
    rng: np.random.Generator,
    *,
    tolerance_cycles_per_day: float = 0.15,
) -> dict[str, float | int]:
    """Liberato et al. (2024) Q: recovery within ±0.15 cycles/day."""
    phases = rng.uniform(0.0, 2.0 * np.pi, size=trials)
    best_index = np.empty(trials, int)
    centered = time - np.mean(time)
    for start in range(0, trials, 128):
        size = min(128, trials - start)
        signal = amplitude_hat * np.sin(
            2.0 * np.pi * frequency_hat * centered[:, None]
            + phases[start : start + size][None, :]
        )
        noise = rng.normal(size=(len(time), size)) * sigma[:, None]
        noise += rng.laplace(0.02, 0.19, size=size)[None, :]
        best_index[start : start + size] = np.argmax(
            scan.power(signal + noise), axis=0
        )
    recovered = scan.frequency[best_index]
    success = np.abs(recovered - frequency_hat) <= tolerance_cycles_per_day
    return {
        "trials": int(trials),
        "tolerance_cycles_per_day": tolerance_cycles_per_day,
        "recovered_within_tolerance": int(np.count_nonzero(success)),
        "Q": float(np.mean(success)),
    }


def two_period_recovery(
    scan: ResidualizedGLS,
    periods_hours: np.ndarray,
    semiamplitudes_mas: np.ndarray,
    observed_values: np.ndarray,
    trials: int,
    seed: int,
    *,
    tolerance_cycles_per_day: float = 0.10,
) -> pd.DataFrame:
    """Recover injected sinusoids on the full grid and at two exact frequencies."""
    frequencies = 24.0 / np.asarray(periods_hours, float)
    if len(frequencies) != 2 or len(semiamplitudes_mas) != 2:
        raise ValueError("Supply exactly two period and semiamplitude pairs")
    if frequencies[0] - frequencies[1] <= 2 * tolerance_cycles_per_day:
        raise ValueError("Frequency windows must be ordered and disjoint")
    fixed_scan = ResidualizedGLS(
        scan.time, scan.sigma, frequencies, base=scan.base_q * scan.sigma[:, None]
    )
    def fixed_comparison(values):
        short, long = fixed_scan.power(values)
        white = values / scan.sigma[:, None]
        white -= scan.base_q @ (scan.base_q.T @ white)
        delta_chi2 = (short - long) * np.sum(white**2, axis=0)
        return short, long, delta_chi2

    _, _, observed_delta_chi2 = fixed_comparison(observed_values[:, None])
    observed_delta_chi2 = float(observed_delta_chi2.item())
    centered = scan.time - scan.time.mean()
    labels = ("short", "long")
    rows = []
    for injection, frequency, amplitude in zip(
        labels, frequencies, semiamplitudes_mas, strict=True
    ):
        # Pair the phases and standardized random errors across the two injections.
        rng = np.random.default_rng(seed)
        full_counts = np.zeros(3, int)
        fixed_counts = np.zeros(3, int)
        observed_gap_count = 0
        for start in range(0, trials, 128):
            size = min(128, trials - start)
            phase = rng.uniform(0.0, 2.0 * np.pi, size=size)
            values = amplitude * np.sin(2 * np.pi * frequency * centered[:, None] + phase)
            values += rng.normal(size=values.shape) * scan.sigma[:, None]
            values += rng.laplace(0.02, 0.19, size=size)[None, :]
            recovered = scan.frequency[np.argmax(scan.power(values), axis=0)]
            distances = np.abs(recovered[:, None] - frequencies)
            within = distances <= tolerance_cycles_per_day
            full_counts[:2] += within.sum(axis=0)
            full_counts[2] += np.count_nonzero(~within.any(axis=1))

            short, long, delta_chi2 = fixed_comparison(values)
            fixed_counts += (
                np.count_nonzero(short > long),
                np.count_nonzero(long > short),
                np.count_nonzero(short == long),
            )
            observed_gap_count += np.count_nonzero(delta_chi2 >= observed_delta_chi2)
        for search, outcomes, counts in (
            ("full grid", (*labels, "other"), full_counts),
            ("fixed frequencies", (*labels, "tie"), fixed_counts),
            ("observed fixed gap", ("at least observed",), (observed_gap_count,)),
        ):
            for outcome, count in zip(outcomes, counts, strict=True):
                fraction = count / trials
                z = 1.959963984540054
                denominator = 1 + z**2 / trials
                center = (fraction + z**2 / (2 * trials)) / denominator
                half_width = z * np.sqrt(
                    fraction * (1 - fraction) / trials + z**2 / (4 * trials**2)
                ) / denominator
                rows.append({
                    "injection": injection,
                    "input_period_h": 24.0 / frequency,
                    "input_semiamplitude_mas": amplitude,
                    "search": search,
                    "recovered": outcome,
                    "count": count,
                    "trials": trials,
                    "fraction": fraction,
                    "wilson95_low": max(0.0, center - half_width),
                    "wilson95_high": min(1.0, center + half_width),
                    "observed_delta_chi2_long_minus_short": observed_delta_chi2,
                })
    return pd.DataFrame(rows)


def ci_algorithm(
    scan: ResidualizedGLS,
    time: np.ndarray,
    sigma: np.ndarray,
    frequency_hat: float,
    amplitude_hat: float,
    trials: int,
    rng: np.random.Generator,
    *,
    trend: bool = False,
) -> dict[str, object]:
    """Algorithm 1 of Liberato et al. (2026), including its WLS refit."""
    centered = time - np.mean(time)
    periods = np.empty(trials, float)
    amplitudes = np.empty(trials, float)
    for start in range(0, trials, 128):
        size = min(128, trials - start)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=size)
        signal = amplitude_hat * np.sin(
            2.0 * np.pi * frequency_hat * centered[:, None] + phases[None, :]
        )
        signal += rng.laplace(0.02, 0.19, size=size)[None, :]
        signal += rng.normal(size=(len(time), size)) * sigma[:, None]
        power = scan.power(signal)
        index = np.argmax(power, axis=0)
        periods[start : start + size] = 24.0 / scan.frequency[index]
        for local, grid_index in enumerate(index):
            fit = wls_fit(
                time,
                signal[:, local],
                sigma,
                float(scan.frequency[grid_index]),
                trend=trend,
            )
            amplitudes[start + local] = fit["amplitude_mas"]
    period_q = exact_order_quantiles(periods)
    amplitude_q = exact_order_quantiles(amplitudes)
    period_half = max(
        period_q["q97_5"] - period_q["q50"],
        period_q["q50"] - period_q["q2_5"],
    )
    amplitude_half = max(
        amplitude_q["q97_5"] - amplitude_q["q50"],
        amplitude_q["q50"] - amplitude_q["q2_5"],
    )
    return {
        "trials": int(trials),
        "period_hours": period_q,
        "period_ci_half_width_hours": float(period_half),
        "amplitude_mas": amplitude_q,
        "amplitude_ci_half_width_mas": float(amplitude_half),
    }


def weighted_pearson(time: np.ndarray, values: np.ndarray, sigma: np.ndarray) -> float:
    weights = sigma ** -2
    mean_time = float(np.dot(weights, time) / weights.sum())
    mean_values = float(np.dot(weights, values) / weights.sum())
    numerator = float(np.dot(weights, (time - mean_time) * (values - mean_values)))
    denominator = float(
        np.sqrt(
            np.dot(weights, (time - mean_time) ** 2)
            * np.dot(weights, (values - mean_values) ** 2)
        )
    )
    return numerator / denominator if denominator > 0 else 0.0


def trend_p_value(
    time: np.ndarray,
    sigma: np.ndarray,
    observed_abs_correlation: float,
    trials: int,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    values = rng.normal(size=(len(time), trials)) * sigma[:, None]
    values += rng.laplace(0.02, 0.19, size=trials)[None, :]
    weights = sigma ** -2
    mean_time = np.dot(weights, time) / weights.sum()
    centered_time = time - mean_time
    mean_values = np.dot(weights, values) / weights.sum()
    centered_values = values - mean_values[None, :]
    numerator = np.sum(weights[:, None] * centered_time[:, None] * centered_values, axis=0)
    denominator = np.sqrt(
        np.sum(weights * centered_time**2)
        * np.sum(weights[:, None] * centered_values**2, axis=0)
    )
    correlations = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    exceedances = int(np.count_nonzero(np.abs(correlations) >= observed_abs_correlation))
    return {
        "trials": int(trials),
        "observed_abs_weighted_correlation": float(observed_abs_correlation),
        "exceedances": exceedances,
        "p_value_fraction": float(exceedances / trials),
    }
