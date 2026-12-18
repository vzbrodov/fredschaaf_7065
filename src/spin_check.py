"""Stress-test trial sidereal periods on a common shape and Gaia splits."""

from pathlib import Path

import numpy as np
import pandas as pd

from physical_models import estimate, load_inputs, rms, training_score
from surface_hypotheses import contact_pose, spin_frame, uniform_surface


def compare_spins(cache, surface, spin, g, g_error, periods):
    """Choose phase on training transits, then refit the linear terms at CCD resolution."""
    lon, lat, _, epoch, phase0, lambert = spin
    average = cache["ccd_weights"]
    representative = average.argmax(axis=1)
    sa = np.hypot(cache["al_sigma_mas"], 1.)
    sg = np.hypot(np.maximum(g_error, .02), .03)
    valid = np.isfinite(g + sg) & (g_error > 0)
    rows = []
    for i, held in enumerate(cache["held"]):
        train = ~held
        raw = cache["point_oc_mas"][i]
        orbit = cache["orbit_design_mas"][i]
        times = cache["emission_jd_tdb"][i]
        vectors = cache["sunward"][i], cache["observerward"][i]
        scan = cache["scan_mas_per_km"][i]
        angle = average @ np.arccos(np.clip(np.sum(vectors[0]*vectors[1], axis=1), -1, 1))
        photo = np.column_stack([np.ones(len(g)), angle-angle.mean()])
        prior = np.column_stack([np.zeros((2, orbit.shape[1])), np.eye(2)])

        def render(period, phase, full):
            idx = slice(None) if full else representative
            pose = contact_pose((lon, lat), period, phase, times[idx], epoch, spin_frame)
            flux, al, plane = uniform_surface(surface, pose, tuple(v[idx] for v in vectors),
                                             scan[idx], lambert)
            if full:
                flux, al, plane = average @ flux, average @ al, average @ plane
            design = np.column_stack([orbit, plane])
            mag = -2.5 * np.log10(flux)
            cost = training_score(raw, g, design, photo, sa, sg, train, train & valid, prior)
            return cost(mag[:, None], al[:, None])[0], mag, al, design

        for period in periods:
            grid = np.arange(0., 360., 10.)
            centre = min(grid, key=lambda p: render(period, p, False)[0])
            phases = np.unique(np.r_[phase0, (centre + np.arange(-6., 7., 2.)) % 360])
            score, phase, mag, al, design = min(
                (score, p, mag, al, design) for p in phases
                for score, mag, al, design in [render(period, p, True)]
            )
            fit = np.linalg.lstsq(
                np.vstack([design[train] / sa[train, None], prior]),
                np.r_[(raw - al)[train] / sa[train], 0., 0.], rcond=None,
            )[0]
            ra = raw - al - design @ fit
            rg = g - mag - photo @ estimate(photo, g - mag, sg, train & valid)
            for j in np.flatnonzero(held):
                rows.append(dict(test="Four blocks" if i < 4 else "Forward", split=i + 1,
                                 transit_id=cache["transit_id"][j], period_h=period,
                                 phase_deg=phase, train_cost=score, shift_km=np.linalg.norm(fit[-2:]),
                                 al_mas=ra[j], g_mag=rg[j] if valid[j] else np.nan))
    predictions = pd.DataFrame(rows)
    scores = predictions.groupby(["test", "period_h"], sort=False).agg(
        n_al=("al_mas", "count"), n_g=("g_mag", "count"), al_rms_mas=("al_mas", rms),
        g_rms_mag=("g_mag", lambda x: rms(x.dropna())),
    )
    return predictions, scores


def main():
    """Run the optional period comparison without executing any notebooks."""
    root = Path(__file__).resolve().parents[1]
    output = root / "results" / "physical_models"
    output.mkdir(parents=True, exist_ok=True)
    geometry, spins, _, surface, g, g_error = load_inputs(root / "data")
    periods = [23.917627, 24.276565, 47.730655, 47.834689, spins[19758][2], 48.553129, 95.085]
    spin_predictions, spin_scores = compare_spins(geometry, surface, spins[19758], g, g_error, periods)
    for _, sample in spin_predictions.groupby("test"):
        sets = [set(group.transit_id) for _, group in sample.groupby("period_h")]
        assert len(sets) == len(periods) and all(ids == sets[0] for ids in sets)
    spin_predictions.to_csv(output / "trial_spin_predictions.csv", index=False)
    spin_scores.to_csv(output / "trial_spin_scores.csv")
    print(spin_scores.round(5).to_string())


if __name__ == "__main__":
    main()
