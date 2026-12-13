"""Build training-only orbital linearizations and per-CCD observing geometry."""

import argparse
from pathlib import Path

from astropy.table import Table
from astropy.time import Time
import numpy as np

from model_orbit import LB, propagate_fpr_state, tcb_offset_to_tdb_jd


def along_scan_variance(ccd, component):
    angle = np.deg2rad(ccd.position_angle_scan.to_numpy())
    sin_angle, cos_angle = np.sin(angle), np.cos(angle)
    east = ccd[f"ra_error_{component}"].to_numpy(dtype=float)
    north = ccd[f"dec_error_{component}"].to_numpy(dtype=float)
    correlation = ccd[f"ra_dec_correlation_{component}"].to_numpy(dtype=float)
    return (east**2 * sin_angle**2 + north**2 * cos_angle**2
            + 2 * correlation * east * north * sin_angle * cos_angle)


def build_geometry(observations, catalogue, planets, asteroids):
    import assist

    obs = Table.read(observations, use_names_over_ids=True).to_pandas()
    source = Table.read(catalogue, use_names_over_ids=True)[0]
    if not obs.number_mp.eq(7065).all() or int(source["number_mp"]) != 7065:
        raise ValueError("Both archive inputs must be for (7065) Fredschaaf")
    accepted = ~obs.obs_rejected_by_fit & np.isfinite(obs.al_orbit_residual)
    ccd = obs.loc[accepted].sort_values("epoch")
    central = obs.groupby("transit_id").epoch.median().sort_values()
    central = central[central.index.isin(ccd.transit_id)]
    transit_ids = central.index.to_numpy(dtype=np.int64)
    groups = transit_ids[:, None] == ccd.transit_id.to_numpy()[None, :]
    random_variance = along_scan_variance(ccd, "random")
    common_variance = along_scan_variance(ccd, "systematic")
    weights = groups / random_variance[None, :]
    precision = weights.sum(axis=1)
    average = weights / precision[:, None]
    sigma = np.sqrt(1 / precision + np.array([np.median(common_variance[g]) for g in groups]))
    archived = average @ ccd.al_orbit_residual
    visits = np.cumsum(np.r_[True, np.diff(central) > 0.5])
    blocks = [np.isin(visits, v) for v in np.array_split(np.unique(visits), 4)]
    tcb_days = central.to_numpy()
    cut = Time("2018-01-01", scale="utc").tcb.jd - 2455197.5
    masks = np.stack([*blocks, tcb_days >= cut])

    ephemeris = assist.Ephem(str(planets), str(asteroids))
    steps = np.array([1e-7] * 3 + [1e-10] * 3)
    initial_state = np.asarray(source["h_state_vector"], dtype=float)
    initial_epoch = float(source["epoch_state_vector"])
    ccd_tcb = ccd.epoch.to_numpy()
    reception = tcb_offset_to_tdb_jd(ccd_tcb)
    earth = np.array([ephemeris.get_particle("Earth", float(t - ephemeris.jd_ref)).xyz for t in reception])
    observer = earth + (1 - LB) * ccd[["x_gaia_geocentric", "y_gaia_geocentric", "z_gaia_geocentric"]].to_numpy()
    angle = np.deg2rad(ccd.position_angle_scan.to_numpy())
    sin_angle, cos_angle = np.sin(angle), np.cos(angle)

    def evaluate(state):
        ra, dec, emission = propagate_fpr_state(
            state, initial_epoch, ccd_tcb, observer, planets_path=planets,
            asteroids_path=asteroids, observer_positions_are_tcb=False,
        )
        east = ((ccd.ra.to_numpy() - ra + 180) % 360 - 180) * np.cos(np.deg2rad(dec)) * 3_600_000
        north = (ccd.dec.to_numpy() - dec) * 3_600_000
        return average @ (east * sin_angle + north * cos_angle), emission, ra, dec

    def jacobian(state, residual):
        return np.column_stack([evaluate(state + delta)[0] - residual for delta in np.diag(steps)])

    def refine(train, errors):
        state = initial_state.copy()
        for _ in range(3):
            residual = evaluate(state)[0]
            design = jacobian(state, residual)
            offset = np.linalg.lstsq(design[train] / errors[train, None],
                                     residual[train] / errors[train], rcond=None)[0]
            state -= steps * offset
        return state

    full_state = refine(np.ones(len(sigma), dtype=bool), sigma)
    audit_rms = np.sqrt(np.mean((evaluate(full_state)[0] - archived)**2))
    columns = ("emission_jd_tdb", "sunward", "observerward", "scan_mas_per_km",
               "point_oc_mas", "orbit_design_mas", "train_state")
    folds = []
    for held in masks:
        state = refine(~held, np.hypot(sigma, 1.0))
        residual, emission, ra, dec = evaluate(state)
        ra, dec = np.deg2rad([ra, dec])
        ray = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
        east = np.column_stack([-np.sin(ra), np.cos(ra), np.zeros(len(ra))])
        north = np.cross(ray, east)
        distance_au = (reception - emission) * ephemeris.c_AU_per_day
        mas_per_km = (180 / np.pi) * 3_600_000 / (149_597_870.7 * distance_au)
        projection = (sin_angle[:, None] * east + cos_angle[:, None] * north) * mas_per_km[:, None]
        sun = np.array([ephemeris.get_particle("Sun", float(t - ephemeris.jd_ref)).xyz for t in emission])
        sunward = sun - (observer + distance_au[:, None] * ray)
        sunward /= np.linalg.norm(sunward, axis=1)[:, None]
        folds.append((emission, sunward, -ray, projection, residual, jacobian(state, residual), state))
        print(f"Prepared orbit for split {len(folds)} of {len(masks)}", flush=True)

    return dict(ccd_id=ccd.observation_id.to_numpy(dtype=np.int64), transit_id=transit_ids,
                transit_tcb_days=tcb_days, al_sigma_mas=sigma, ccd_weights=average,
                visit=visits, held=masks, archive_oc_mas=np.asarray(archived),
                archive_refit_rms_mas=audit_rms,
                **{key: np.stack(value) for key, value in zip(columns, zip(*folds, strict=True), strict=True)})


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=data / "dr4_7065_observation-result.vot")
    parser.add_argument("--catalogue", type=Path, default=data / "dr4_7065_source.vot")
    parser.add_argument("--planets", type=Path, required=True)
    parser.add_argument("--asteroids", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=data / "gaia_dr4_model_geometry.npz")
    args = parser.parse_args()
    geometry = build_geometry(args.observations, args.catalogue, args.planets, args.asteroids)
    np.savez_compressed(args.output, **geometry)
    print(f"Full-arc check against archived AL: {geometry['archive_refit_rms_mas']:.3f} mas RMS")


if __name__ == "__main__":
    main()
