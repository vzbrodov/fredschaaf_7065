"""Weighted period search and seasonal prediction for the MPC photometry."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation


ORDERS = ((1,), (1, 2), (1, 2, 3, 4))
FAMILIES = {"24 h": (23.8, 24.7), "48 h": (47.6, 49.4),
            "73 h": (71.4, 74.1), "95 h": (94.7, 95.4), "97 h": (95.4, 98.8)}
POLES = {"time only": None, "DAMIT 19758": (249, 43), "DAMIT 19759": (75, 26)}
FLOOR = 0.05


def waves(time, frequency, harmonics, phase_offset=0.0):
    phase = np.asarray(frequency)[..., None] * time + phase_offset
    angle = 2 * np.pi * phase[..., None] * harmonics
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(*angle.shape[:-1], -1)


class Profile:
    def __init__(self, data, weights, baseline, phase_offset=0.0):
        self.time = data.time.to_numpy()
        self.magnitude = data.magnitude.to_numpy()
        self.weights = weights
        self.baseline = baseline
        self.phase_offset = phase_offset
        self.root = np.sqrt(weights)
        u, singular, _ = np.linalg.svd(self.baseline * self.root[:, None], full_matrices=False)
        self.space = u[:, singular > singular[0] * max(self.baseline.shape) * np.finfo(float).eps]
        y = self.magnitude * self.root
        self.y = y - self.space @ (self.space.T @ y)
        self.null = self.y @ self.y

    def grid(self, frequencies, *, orders=ORDERS):
        scores = np.empty((len(frequencies), len(orders)))
        for start in range(0, len(frequencies), 128):
            batch = frequencies[start:start + 128]
            x = waves(self.time, batch, np.array(orders[-1]), self.phase_offset) * self.root[:, None]
            x -= self.space @ (self.space.T @ x)
            gram = np.swapaxes(x, -1, -2) @ x
            rhs = np.swapaxes(x, -1, -2) @ self.y
            for column, harmonics in enumerate(orders):
                n = 2 * len(harmonics)
                right = rhs[:, :n, None]
                coefficients = np.linalg.solve(gram[:, :n, :n], right)
                scores[start:start + len(batch), column] = self.null - (right * coefficients).sum((1, 2))
        return scores

    def fit(self, frequency, harmonics):
        design = np.column_stack([self.baseline, waves(self.time, frequency, np.array(harmonics),
                                                       self.phase_offset)])
        coefficients = np.linalg.lstsq(design * self.root[:, None], self.magnitude * self.root, rcond=None)[0]
        residuals = self.magnitude - design @ coefficients
        return np.sum(self.weights * residuals**2), coefficients, residuals


def ranked_minima(profile, frequencies, scores, harmonics):
    step = frequencies[1] - frequencies[0]
    candidates, = np.where(np.isfinite(scores))
    locals_, _ = find_peaks(-scores)
    idx = np.unique(np.r_[locals_[np.argsort(scores[locals_])[:15]],
                          candidates[np.argsort(scores[candidates])[:2]], 0, len(scores) - 1])
    minima = []
    for i in idx:
        trial = minimize_scalar(lambda f: profile.fit(f, harmonics)[0], method="bounded",
            bounds=(max(frequencies[0], frequencies[i] - step),
                    min(frequencies[-1], frequencies[i] + step)), options={"xatol": 1e-11})
        minima.append((trial.fun, 24 / trial.x))
        if i in (0, len(scores) - 1):
            minima.append((scores[i], 24 / frequencies[i]))
    ranked = []
    for score, period in sorted(minima):
        if all(abs(24 / period - 24 / existing) > step for _, existing in ranked):
            ranked.append((score, period))
    return ranked


def prepared(path, *, all_reported_errors=False):
    all_points = pd.read_csv(path, dtype={"station": str}).sort_values("emission_jd_tdb")
    usable = all_points.sigma_mag.gt(0) & np.isfinite(all_points.sigma_mag) & all_points.band.notna()
    if not all_reported_errors:
        usable &= all_points["mode"].eq("CCD")
    data = all_points.loc[usable].copy()
    data["calibration"] = data[["station", "band", "photcat"]].fillna("?").agg("/".join, axis=1)
    if not all_reported_errors:
        data = data.loc[data.groupby("calibration").sigma_mag.transform("size").ge(25)].copy()
    data["time"] = data.emission_jd_tdb - data.emission_jd_tdb.min()
    data["magnitude"] = data.m_1au_mag
    data["window"] = data.time.diff().gt(75).cumsum()
    data["night"] = np.floor(data.reception_jd_utc).astype(int)
    return data


def design(data):
    calibration = pd.get_dummies(data.calibration, dtype=float).to_numpy()
    bands = pd.get_dummies(data.band, dtype=float).to_numpy()
    phase = (data.phase_deg.to_numpy() - 15) / 10
    # Band-dependent linear phase laws with a common curvature term.
    return np.column_stack([calibration, bands * phase[:, None], phase**2])


def weights(data, label):
    variance = data.sigma_mag.to_numpy()**2
    if label == "MPC":
        return 1 / variance
    variance += FLOOR**2
    if label == "MPC + floor":
        return 1 / variance
    counts = data.groupby(["calibration", "night"]).sigma_mag.transform("size").to_numpy()
    return 1 / (variance * counts)


def phase_offset(data, pole):
    if pole is None:
        return np.zeros(len(data))
    longitude, latitude = pole
    frame = (Rotation.from_euler("x", 23.439291111, degrees=True)
             * Rotation.from_euler("z", longitude, degrees=True)
             * Rotation.from_euler("y", 90 - latitude, degrees=True))
    sun = data[["sun_x", "sun_y", "sun_z"]].to_numpy()
    observer = data[["observer_x", "observer_y", "observer_z"]].to_numpy()
    bisector = frame.inv().apply(sun + observer)
    return -np.arctan2(bisector[:, 1], bisector[:, 0]) / (2 * np.pi)


def frequencies(lo, hi, span):
    start, end = 24 / hi, 24 / lo
    return np.linspace(start, end, int(np.ceil((end - start) * span * 8)) + 1)


def plot_period_search(data, lower, upper):
    """Scan the same trial periods with one and two harmonics."""
    frequency = frequencies(lower, upper, data.time.max())
    profile = Profile(data, weights(data, "MPC + floor"), design(data))
    orders = ORDERS[:2]
    scores = profile.grid(frequency, orders=orders)
    periods = 24 / frequency
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.5), sharex=True, sharey=True,
                             layout="constrained")
    results = []
    for column, (ax, harmonics, title) in enumerate(zip(
        axes, orders, ("One harmonic", "Two harmonics"), strict=True
    )):
        dof = len(data) - profile.space.shape[1] - 2 * len(harmonics)
        minima = ranked_minima(profile, frequency, scores[:, column], harmonics)[:3]
        ax.plot(periods, scores[:, column] / dof, color="#225d82", lw=0.7, rasterized=True)
        for rank, (chi2, period) in enumerate(minima, start=1):
            results.append({"harmonics": len(harmonics), "rank": rank, "period_h": period,
                            "reduced_chi2": chi2 / dof})
        best_score, best_period = minima[0]
        best = best_score / dof
        ax.scatter(best_period, best, color="#a53925", zorder=4, label=f"{best_period:.3f} h")
        ax.set(title=title, ylabel=r"Reduced $\chi^2$", xscale="log", xlim=(lower, upper))
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
    ticks = [lower, *(tick for tick in (8, 12, 24, 48) if lower < tick < upper), upper]
    axes[-1].set(xlabel="Trial period (h)")
    axes[-1].set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    return fig, pd.DataFrame(results)


def forecast(data, weight_label, geometry, intervals):
    calibration = design(data)
    weight = weights(data, weight_label)
    offset = phase_offset(data, POLES[geometry])
    y = data.magnitude.to_numpy()
    time = data.time.to_numpy()
    records = []
    for season in data.window.unique():
        candidate = data.window.eq(season)
        allowed = data.calibration.isin(data.loc[~candidate, "calibration"])
        held = (candidate & allowed).to_numpy()
        train = ~candidate.to_numpy()
        if not held.any():
            continue
        profile = Profile(data.loc[train], weight[train], calibration[train], offset[train])
        for family, freq in intervals.items():
            scores = profile.grid(freq)
            for index, harmonics in enumerate(ORDERS):
                if len(harmonics) == 1:
                    continue
                _, period = ranked_minima(profile, freq, scores[:, index], harmonics)[0]
                _, coeff, _ = profile.fit(24 / period, harmonics)
                wave = waves(time[held], 24 / period, np.array(harmonics), offset[held])
                residual = y[held] - np.column_stack([calibration[held], wave]) @ coeff
                records.append(dict(geometry=geometry, season=season, family=family,
                    order=len(harmonics), period_h=period, n=int(held.sum()),
                    score=np.sum(weight[held] * residual**2), weight=weight[held].sum()))
                if family == "48 h" and len(harmonics) == 2:
                    even = (2,)
                    _, even_coeff, _ = profile.fit(24 / period, even)
                    even_wave = waves(time[held], 24 / period, np.array(even), offset[held])
                    residual = y[held] - np.column_stack([calibration[held], even_wave]) @ even_coeff
                    records.append(dict(geometry=geometry, season=season, family="48 h, even",
                        order=2, period_h=period, n=int(held.sum()),
                        score=np.sum(weight[held] * residual**2), weight=weight[held].sum()))
    return pd.DataFrame(records)


def compare_rotation_halves(data):
    """Fit the long cycle and compare both hypotheses on held-out seasons."""
    interval = frequencies(*FAMILIES["48 h"], data.time.max())
    profile = Profile(data, weights(data, "MPC + floor"), design(data))
    _, period = ranked_minima(profile, interval, profile.grid(interval)[:, 1], ORDERS[1])[0]
    trial = 24 / period
    full_score, full_coefficients, _ = profile.fit(trial, ORDERS[1])
    even_score, even_coefficients, _ = profile.fit(trial, (2,))
    phase = (profile.time * trial) % 1

    # Put every group on the scale of the largest calibration group at one phase angle.
    group = data.calibration.value_counts().index[0]
    indices = np.flatnonzero(data.calibration.eq(group))
    angles = data.phase_deg.to_numpy()[indices]
    reference_index = indices[np.argmin(np.abs(angles - np.median(angles)))]
    reference_point = data.iloc[reference_index]
    station, band, angle = reference_point[["station", "band", "phase_deg"]]
    reference_mag = profile.baseline[reference_index] @ full_coefficients[:-4]
    adjusted = profile.magnitude - profile.baseline @ full_coefficients[:-4] + reference_mag
    curves = (np.r_[reference_mag, even_coefficients[-2:]],
              np.r_[reference_mag, full_coefficients[-4:]])

    held = forecast(data, "MPC + floor, nights", "time only", {"48 h": interval})
    held = held.loc[held["order"].eq(2)]
    totals = held.groupby("family")[["score", "weight", "n"]].sum()
    comparison = []
    for family, score, n_harmonics, period_hours in [
        ("48 h, even", even_score, 1, period / 2),
        ("48 h", full_score, 2, period),
    ]:
        dof = len(data) - profile.space.shape[1] - 2 * n_harmonics
        comparison.append({
            "family": family, "period_h": period_hours, "reduced_chi2": score / dof,
            "held_rms_mag": np.sqrt(totals.at[family, "score"] / totals.at[family, "weight"]),
            "n_held": int(totals.at[family, "n"]),
        })
    return pd.DataFrame(comparison), phase, adjusted, curves, (station, band, angle)


def phase_bin_means(phase, magnitude, point_weights, night_codes, draws, n_bins):
    bins = (phase * n_bins).astype(int)
    weighted_magnitude = np.zeros((draws.shape[1], n_bins))
    bin_weights = np.zeros_like(weighted_magnitude)
    np.add.at(weighted_magnitude, (night_codes, bins), point_weights * magnitude)
    np.add.at(bin_weights, (night_codes, bins), point_weights)

    n_nights = (bin_weights > 0).sum(axis=0)
    keep = n_nights >= 5
    numerator = draws @ weighted_magnitude[:, keep]
    denominator = draws @ bin_weights[:, keep]
    samples = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                        where=denominator > 0)
    low, high = np.nanpercentile(samples, [16, 84], axis=0)
    mean = weighted_magnitude[:, keep].sum(axis=0) / bin_weights[:, keep].sum(axis=0)
    return pd.DataFrame({
        "phase": (np.arange(n_bins)[keep] + 0.5) / n_bins,
        "mean_mag": mean, "p16_mag": low, "p84_mag": high, "n_nights": n_nights[keep],
    })


def plot_binned_rotation(data, phase, magnitude, curves, reference, period, *, seed, bins_per_half=12):
    """Plot independently binned short and long folds on one magnitude scale."""
    night_codes, nights = pd.factorize(data.night)
    point_weights = weights(data, "MPC + floor, nights")
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(nights), np.full(len(nights), 1 / len(nights)), size=1000)
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.6), sharey=True, layout="constrained")
    cycle = np.linspace(0, 1, 400)
    station, band, angle = reference
    folded = []
    for ax, (fold_phase, fold_period, coef, n_bins, color, label) in zip(axes, [
        (2 * phase % 1, period / 2, curves[0], bins_per_half, "#225d82", "One harmonic"),
        (phase, period, curves[1], 2 * bins_per_half, "#ad432c", "Two harmonics"),
    ], strict=True):
        bins = phase_bin_means(fold_phase, magnitude, point_weights, night_codes, draws, n_bins)
        folded.append(bins.assign(fold_period_h=fold_period))
        curve = coef[0] + waves(cycle, 1.0, np.arange(1, len(coef) // 2 + 1)) @ coef[1:]
        ax.plot(cycle, curve, color="#363636", lw=1.2, label=label)
        ax.vlines(bins.phase, bins.p16_mag, bins.p84_mag, color=color, lw=1.1)
        ax.scatter(bins.phase, bins.mean_mag, color=color, s=23, zorder=3, label="Binned measurements")
        ax.set(title=f"Fold at {fold_period:.3f} h", xlabel="Fold phase", xlim=(0, 1),
               ylabel=f"Adjusted {band} magnitude")
        ax.grid(axis="y", color="#dedede", lw=0.6)
        ax.legend(frameon=False)
    axes[0].invert_yaxis()
    fig.suptitle(f"ATLAS {station} {band} scale · distances 1 au · solar phase angle {angle:.1f}°")
    return fig, pd.concat(folded, ignore_index=True)
