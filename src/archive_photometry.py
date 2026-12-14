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

    def grid(self, frequencies):
        scores = np.empty((len(frequencies), len(ORDERS)))
        for start in range(0, len(frequencies), 128):
            batch = frequencies[start:start + 128]
            x = waves(self.time, batch, np.array(ORDERS[-1]), self.phase_offset) * self.root[:, None]
            x -= self.space @ (self.space.T @ x)
            gram = np.swapaxes(x, -1, -2) @ x
            rhs = np.swapaxes(x, -1, -2) @ self.y
            for column, harmonics in enumerate(ORDERS):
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


def prepared(path):
    all_points = pd.read_csv(path, dtype={"station": str}).sort_values("emission_jd_tdb")
    data = all_points.loc[all_points.sigma_mag.notna() & all_points.band.notna() &
                          all_points["mode"].eq("CCD")].copy()
    data["calibration"] = data[["station", "band", "photcat"]].fillna("?").agg("/".join, axis=1)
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


def write_selection(output, data):
    selected = data[["archive_id", "calibration", "window", "night"]].assign(
        sigma_mpc_mag=data.sigma_mag,
        sigma_with_floor_mag=np.hypot(data.sigma_mag, FLOOR),
        night_weight_mag_inv2=weights(data, "MPC + floor, nights"))
    selected.to_csv(output / "period_selection.csv", index=False)


def frequencies(lo, hi, span):
    start, end = 24 / hi, 24 / lo
    return np.linspace(start, end, int(np.ceil((end - start) * span * 8)) + 1)


def summarize(data, label, weight_label, geometry, intervals, full_grid=None):
    weight = weights(data, weight_label)
    profile = Profile(data, weight, design(data), phase_offset(data, POLES[geometry]))
    records = []
    for family, freq in intervals.items():
        scores = full_grid if family == "all" and full_grid is not None else profile.grid(freq)
        for column, harmonics in enumerate(ORDERS):
            best = ranked_minima(profile, freq, scores[:, column], harmonics)
            for rank, (score, period) in enumerate(best[:8] if family == "all" else best[:1], start=1):
                records.append(dict(sample=label, weights=weight_label, geometry=geometry, family=family,
                    order=len(harmonics), rank=rank, n=len(data), period_h=period, score=score,
                    null_score=profile.null, rms_mag=np.sqrt(score / weight.sum())))
    return pd.DataFrame(records)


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


def plot_periodogram(output, profile, freq, scores, minima, order, filename):
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    peaks = minima.loc[minima["order"].eq(order) & minima["rank"].le(2)]
    degrees_of_freedom = len(profile.time) - profile.space.shape[1] - 2 * order
    ax.plot(24 / freq, scores[:, order - 1] / degrees_of_freedom,
            color="#225d82", lw=0.7, rasterized=True)
    ax.scatter(peaks.period_h, peaks.score / degrees_of_freedom, color="#a53925", zorder=4)
    ax.set(xscale="log", xlim=(24 / freq[-1], 24 / freq[0]),
           title="One harmonic" if order == 1 else "Two harmonics",
           xlabel="Trial period (h)", ylabel=r"Reduced $\chi^2$")
    ticks = [4, 8, 12, 24, 48, 96, 200]
    ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / filename, dpi=200)
    return fig


def plot_phase_fold(output, profile, minima, data):
    fig, ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    best = minima.query("order == 2 and rank == 1").iloc[0]
    # Preserve the magnitude scale in one native passband and calibration group.
    sample = data.calibration.value_counts().index[0]
    mask = data.calibration.eq(sample).to_numpy()
    freq_best = 24 / best.period_h
    _, coeff, _ = profile.fit(freq_best, ORDERS[1])
    phase = (profile.time * freq_best) % 1
    reference = data.loc[mask, "phase_deg"].median()
    row = np.flatnonzero(mask)[np.argmin(np.abs(data.loc[mask, "phase_deg"] - reference))]
    zero_point = profile.baseline[row] @ coeff[:-4]
    magnitude = profile.magnitude[mask] - profile.baseline[mask] @ coeff[:-4] + zero_point
    ax.errorbar(phase[mask], magnitude, data.loc[mask, "sigma_mag"].to_numpy(),
                fmt=".", color="#447c98", ms=3, lw=0.5, alpha=0.35, rasterized=True)
    p = np.linspace(0, 1, 400)
    curve = zero_point + waves(p, 1., np.array(ORDERS[1])) @ coeff[-4:]
    ax.plot(p, curve, lw=1.8, color="#a53925", label="Two-harmonic fit")
    ax.set(xlabel=f"Phase at trial period {best.period_h:.3f} h",
           ylabel=f"Adjusted {data.loc[mask, 'band'].iloc[0]} magnitude")
    ax.set_title(f"MPC station {data.loc[mask, 'station'].iloc[0]}", loc="left")
    ax.invert_yaxis()
    ax.legend(frameon=False)
    fig.savefig(output / "archive_phase_fold.pdf")
    return fig


def compare_subsets(data, intervals):
    atlas = data.station.isin(["T05", "T08", "M22", "W68"])
    subsets = {"all": data, "ATLAS o": data.loc[atlas & data.band.eq("o")],
               "ATLAS c": data.loc[atlas & data.band.eq("c")], "outside ATLAS": data.loc[~atlas],
               "matched to DAMIT": data.loc[data.matched_damit],
               "unmatched to DAMIT": data.loc[~data.matched_damit]}
    records = []
    for label, subset in subsets.items():
        weight = weights(subset, "MPC + floor, nights")
        for geometry, pole in POLES.items():
            profile = Profile(subset, weight, design(subset), phase_offset(subset, pole))
            best = {}
            for family in ("24 h", "48 h"):
                freq = intervals[family]
                best[family] = ranked_minima(profile, freq, profile.grid(freq)[:, 1], ORDERS[1])[0]
            for description, period in [("Best 24 h", best["24 h"][1]),
                                        ("Best 48 h", best["48 h"][1]),
                                        ("DAMIT period", 48.495),
                                        ("Gaia astrometric candidate", 95.085)]:
                score = profile.fit(24 / period, ORDERS[1])[0]
                records.append(dict(sample=label, n=len(subset), geometry=geometry,
                    candidate=description, period_h=period, score=score,
                    rms_mag=np.sqrt(score / weight.sum())))
    return pd.DataFrame(records)


def write_diagnostics(output, data, intervals):
    hold = pd.concat([forecast(data, "MPC + floor, nights", geo, intervals) for geo in POLES])
    hold.to_csv(output / "held_seasons.csv", index=False)
    summary = hold.groupby(["geometry", "family", "order"])[["score", "weight", "n"]].sum().reset_index()
    summary["rms_mag"] = np.sqrt(summary.score / summary.weight)
    summary.to_csv(output / "held_summary.csv", index=False)
    compare_subsets(data, intervals).to_csv(output / "subsets.csv", index=False)
    return summary
