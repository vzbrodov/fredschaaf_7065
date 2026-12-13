"""Fit and compare Fredschaaf photocentre models on the same Gaia splits."""

from itertools import product
import json

import numpy as np
import pandas as pd

from mass_centre import cells_for_mesh, minimum_contrast
from surface_hypotheses import (
    bright_patch_predictions, contact_density_floor, contact_pose,
    contact_predictions, flattened_contact, sphere_directions, spin_frame, uniform_surface,
)


UNIFORM = "Uniform DAMIT 19758"
SHIFT = "Displaced centre of mass"
SPOT = "Bright patch on DAMIT 19758"
SHIFT_SPOT = "Displaced centre of mass and bright patch"
CONTACT_PERIODS = (48.495, 95.085, 96.990)
DIAMETER_KM = 15.977


def rms(values):
    return np.sqrt(np.mean(np.asarray(values)**2))


def estimate(design, response, errors, train):
    return np.linalg.lstsq(design[train] / errors[train, None],
                           response[train] / errors[train], rcond=None)[0]


def training_score(al, g, orbit, photometry, al_sigma, g_sigma, train, g_train, prior=None):
    """Profile out the AL and G coefficients, including an optional Gaussian AL prior."""
    al_design = orbit[train] / al_sigma[train, None]
    if prior is not None:
        al_design = np.vstack([al_design, prior])
    al_basis = np.linalg.qr(al_design, mode="reduced")[0]
    g_basis = np.linalg.qr(photometry[g_train] / g_sigma[g_train, None], mode="reduced")[0]

    def loss(predicted_g, predicted_al):
        a = (al[train, None] - predicted_al[train]) / al_sigma[train, None]
        if prior is not None:
            a = np.vstack([a, np.zeros((len(prior), a.shape[1]))])
        m = (g[g_train, None] - predicted_g[g_train]) / g_sigma[g_train, None]
        a -= al_basis @ (al_basis.T @ a)
        m -= g_basis @ (g_basis.T @ m)
        return np.sum(a**2, axis=0) + np.sum(m**2, axis=0)

    return loss


def fit_displacement(surface_al, raw_al, design, prior, al_sigma, train, cells):
    """Refit the orbit and check that the inferred displacement has a physical density solution."""
    coefficients = np.linalg.lstsq(
        np.vstack([design[train] / al_sigma[train, None], prior]),
        np.r_[(raw_al - surface_al)[train] / al_sigma[train], np.zeros(len(prior))],
        rcond=None,
    )[0]
    target_com = -np.r_[coefficients[-2:], 0.]
    com, contrast, margin = minimum_contrast(cells, target_com)
    np.testing.assert_allclose(com, target_com, atol=1e-6)
    parameters = dict(com_x_km=com[0], com_y_km=com[1], com_shift_km=np.linalg.norm(com),
                      min_density_contrast=contrast, principal_moment_margin_km2=margin)
    return surface_al - design[:, -2:] @ com[:2], coefficients[:-2], parameters


def select_patch(surface, spin, emission, geometry, scan, average, loss):
    lon, lat, period, epoch, phase, lambert = spin
    pose = contact_pose((lon, lat), period, phase, emission, epoch, spin_frame)
    directions = sphere_directions(72)
    trials = bright_patch_predictions(
        surface, pose, geometry, scan, average, lambert, (10, 20, 30, 45),
        directions, (1.25, 1.5, 2., 3., 5.),
    )
    best_score = np.inf
    for radius, ratio, mag, al in trials:
        scores = loss(mag, al)
        k = int(np.argmin(scores))
        if scores[k] < best_score:
            best_score = scores[k]
            direction = directions[k]
            centres, _, areas = surface
            radial = centres / np.linalg.norm(centres, axis=1, keepdims=True)
            illuminated_patch = radial @ direction >= np.cos(np.deg2rad(radius))
            parameters = dict(period_h=period, patch_radius_deg=radius, reflectance_ratio=ratio,
                              patch_lon_deg=np.rad2deg(np.arctan2(direction[1], direction[0])) % 360,
                              patch_lat_deg=np.rad2deg(np.arcsin(direction[2])),
                              patch_area_fraction=areas[illuminated_patch].sum() / areas.sum())
            best = mag[:, k], al[:, k], parameters
    return best


def select_contact(period, poles, spin, emission, geometry, scan, average, loss):
    ratios = (.4, .65, 1., 1.55, 2.5)
    epoch, lambert = spin[3], spin[-1]
    representative = average.argmax(axis=1)
    short_emission = emission[representative]
    short_geometry = tuple(vector[representative] for vector in geometry)
    short_scan = scan[representative]
    transit_identity = np.eye(len(average))

    def evaluate(grid, facets, times, vectors, projection, reducer):
        for pole, phase, radii in grid:
            pose = contact_pose(pole, period, phase, times, epoch, spin_frame)
            for q, mag, al in contact_predictions(
                pose, vectors, projection, reducer, DIAMETER_KM, lambert, radii, ratios, facets,
            ):
                scores = loss(mag, al)
                k = int(np.argmin(scores))
                yield scores[k], pole, phase, q, k, mag[:, k], al[:, k]

    grid = [(pole, phase, (.4, .6, .8, 1.)) for pole, phase in product(poles, np.arange(0., 360., 30.))]
    coarse = sorted(evaluate(grid, 256, short_emission, short_geometry, short_scan, transit_identity),
                    key=lambda item: item[0])
    fine = set()
    for _, pole, phase, q, *_ in coarse[:2]:
        radii = tuple(np.unique(np.round(np.clip(q + np.array([-.1, 0., .1]), .4, 1.), 2)))
        fine.update((pole, (phase + dphase) % 360, radii) for dphase in (-10., -5., 0., 5., 10.))
    refined = sorted(evaluate(sorted(fine), 512, short_emission, short_geometry, short_scan, transit_identity),
                     key=lambda item: item[0])
    final_grid = [(pole, phase, (q,)) for _, pole, phase, q, *_ in refined[:2]]
    _, pole, phase, q, k, mag, al = min(
        evaluate(final_grid, 2048, emission, geometry, scan, average), key=lambda item: item[0],
    )
    pose = contact_pose(pole, period, phase, emission, epoch, spin_frame)
    _, mag_coarse, al_coarse = next(contact_predictions(
        pose, geometry, scan, average, DIAMETER_KM, lambert, (q,), (ratios[k],), 1024,
    ))
    parameters = dict(period_h=period, pole_lon_deg=pole[0], pole_lat_deg=pole[1],
                      phase_deg=phase, radius_ratio=q, reflectance_ratio=ratios[k],
                      density_floor_kg_m3=contact_density_floor(q, period),
                      g_resolution_rms_mag=rms(mag - mag_coarse[:, 0]),
                      al_resolution_rms_mas=rms(al - al_coarse[:, 0]))
    return mag, al, parameters


def fit_models(cache, spins, triangles, surface, g, g_error,
               *, single_body=(UNIFORM, SHIFT, SPOT, SHIFT_SPOT), contact=True,
               reference_model=19758):
    """Return held-out measurements, forecasts and training parameters by split."""
    average = cache["ccd_weights"]
    al_sigma = np.hypot(cache["al_sigma_mas"], 1.0)
    g_sigma = np.hypot(np.maximum(g_error, .02), .03)
    usable_g = np.isfinite(g + g_sigma) & (g_error > 0)
    g = np.where(usable_g, g, np.nan)
    poles = [(lon, lat + change) for lon, lat, *_ in spins.values() for change in (0., -20., 20.)]
    spin = spins[reference_model]
    lon, lat, period, epoch, phase, lambert = spin
    cells = cells_for_mesh(triangles)
    forecasts, parameters = [], []

    for index, held in enumerate(cache["held"]):
        test = "Four withheld blocks" if index < 4 else "Forecast 2018–2019"
        fold = index + 1 if index < 4 else 1
        train = ~held
        g_train = train & usable_g
        archived_al = cache["archive_oc_mas"]
        raw_al = cache["point_oc_mas"][index]
        orbit = cache["orbit_design_mas"][index]
        emission = cache["emission_jd_tdb"][index]
        geometry = cache["sunward"][index], cache["observerward"][index]
        scan = cache["scan_mas_per_km"][index]
        phase_angle = average @ np.arccos(np.clip(np.einsum("ij,ij->i", *geometry), -1, 1))
        photometry = np.column_stack([np.ones(len(g)), phase_angle - phase_angle.mean()])
        loss = training_score(raw_al, g, orbit, photometry, al_sigma, g_sigma, train, g_train)

        pose = contact_pose((lon, lat), period, phase, emission, epoch, spin_frame)
        flux, al, plane = uniform_surface(surface, pose, geometry, scan, lambert)
        uniform_g = -2.5 * np.log10(average @ flux)
        uniform_al = average @ al
        plane = average @ plane

        models, fitted_orbits = {}, {}
        if UNIFORM in single_body:
            models[UNIFORM] = uniform_g, uniform_al, dict(period_h=period)
        if SPOT in single_body:
            models[SPOT] = select_patch(surface, spin, emission, geometry, scan, average, loss)
        if SHIFT in single_body or SHIFT_SPOT in single_body:
            # A 1 km Gaussian prior on each equatorial displacement component.
            design = np.column_stack([orbit, plane])
            prior = np.column_stack([np.zeros((2, orbit.shape[1])), np.eye(2)])
            if SHIFT in single_body:
                al, correction, details = fit_displacement(
                    uniform_al, raw_al, design, prior, al_sigma, train, cells,
                )
                models[SHIFT] = uniform_g, al, dict(period_h=period, **details)
                fitted_orbits[SHIFT] = correction
            if SHIFT_SPOT in single_body:
                combined_loss = training_score(
                    raw_al, g, design, photometry, al_sigma, g_sigma, train, g_train, prior=prior,
                )
                patch_g, patch_al, patch_params = select_patch(
                    surface, spin, emission, geometry, scan, average, combined_loss,
                )
                al, correction, details = fit_displacement(
                    patch_al, raw_al, design, prior, al_sigma, train, cells,
                )
                models[SHIFT_SPOT] = patch_g, al, dict(**patch_params, **details)
                fitted_orbits[SHIFT_SPOT] = correction
        if contact:
            for contact_period in CONTACT_PERIODS:
                models[f"Contact {contact_period:.3f} h"] = select_contact(
                    contact_period, poles, spin, emission, geometry, scan, average, loss,
                )

        for name, (model_g, model_al, details) in models.items():
            orbit_fit = fitted_orbits[name] if name in fitted_orbits else estimate(
                orbit, raw_al - model_al, al_sigma, train,
            )
            pred_al = model_al + orbit @ orbit_fit
            pred_g = model_g + photometry @ estimate(photometry, g - model_g, g_sigma, g_train)
            label = name.replace("DAMIT 19758", f"DAMIT {reference_model}")
            forecasts.append(pd.DataFrame(dict(
                test=test, fold=fold, model=label, transit_id=cache["transit_id"][held],
                visit=cache["visit"][held], epoch_tcb_days=cache["transit_tcb_days"][held],
                archive_oc_mas=archived_al[held], point_oc_mas=raw_al[held],
                al_model_photocentre_mas=model_al[held], al_prediction_mas=pred_al[held],
                al_residual_mas=(raw_al - pred_al)[held], g_observed_mag=g[held],
                g_prediction_mag=pred_g[held], g_residual_mag=(g - pred_g)[held],
            )))
            parameters.append(dict(
                test=test, fold=fold, model=label, **details,
                training_al_chi2=np.sum(((raw_al - pred_al)[train] / al_sigma[train])**2),
                training_g_chi2=np.sum(((g - pred_g)[g_train] / g_sigma[g_train])**2),
            ))
        print(f"{test}, split {fold}: {int(held.sum())} withheld AL transits", flush=True)
    return pd.concat(forecasts, ignore_index=True), pd.DataFrame(parameters)


def predict_template(parameters, surface, spin, emission, geometry, scan):
    """Predict G and AL for a single selected template without CCD aggregation."""
    lon, lat, period, epoch, phase, lambert = spin
    if parameters.model.startswith("Contact"):
        pole = parameters.pole_lon_deg, parameters.pole_lat_deg
        pose = contact_pose(pole, parameters.period_h, parameters.phase_deg, emission, epoch, spin_frame)
        if parameters.model == "Contact joint shape":
            return flattened_contact(pose, geometry, scan, None, DIAMETER_KM, lambert,
                                     parameters.radius_ratio, parameters.reflectance_ratio,
                                     parameters.c_over_a, 2048)
        _, mag, al = next(contact_predictions(
            pose, geometry, scan, None, DIAMETER_KM, lambert,
            (parameters.radius_ratio,), (parameters.reflectance_ratio,), 2048,
        ))
        return mag[:, 0], al[:, 0]

    pose = contact_pose((lon, lat), period, phase, emission, epoch, spin_frame)
    if parameters.model in (SPOT, SHIFT_SPOT):
        phi, theta = np.deg2rad([parameters.patch_lon_deg, parameters.patch_lat_deg])
        direction = np.array([[np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)]])
        _, _, mag, al = next(bright_patch_predictions(
            surface, pose, geometry, scan, None, lambert,
            (parameters.patch_radius_deg,), direction, (parameters.reflectance_ratio,),
        ))
        al = al[:, 0]
        if parameters.model == SHIFT_SPOT:
            offset = pose.inv().apply(scan)[:, :2]
            al = al - offset @ np.array([parameters.com_x_km, parameters.com_y_km])
        return mag[:, 0], al

    flux, al, plane = uniform_surface(surface, pose, geometry, scan, lambert)
    if parameters.model == SHIFT:
        al -= plane @ np.array([parameters.com_x_km, parameters.com_y_km])
    return -2.5 * np.log10(flux), al


def ground_forecast(path, models, surface, spin, cutoff_jd, return_points=False):
    """Score the before-2018 Gaia templates against independent ground photometry."""
    from scipy.spatial.transform import Rotation

    entries = json.loads(path.read_text())
    data = pd.concat([
        pd.DataFrame(np.loadtxt(entry["LightCurve"]["points"].splitlines()), columns=[
            "jd", "flux", "sun_x", "sun_y", "sun_z", "obs_x", "obs_y", "obs_z",
        ]).assign(series=entry["LightCurve"]["id"])
        for entry in entries if entry["LightCurve"]["id"] != "50809"
    ], ignore_index=True).sort_values("jd")
    time = data.jd.to_numpy()
    train = time < cutoff_jd
    data["season"] = data.jd.diff().gt(75).cumsum()
    data["night"] = np.floor(time).astype(int)
    weight = 1 / data.groupby(["series", "night"]).jd.transform("size").to_numpy()
    groups = pd.Categorical(list(zip(data.series, data.season, train, strict=True))).codes

    def remove_zero_points(values):
        totals = np.bincount(groups, weights=values * weight)
        return values - (totals / np.bincount(groups, weights=weight))[groups]

    ecliptic_to_icrs = Rotation.from_euler("x", 23.439291111, degrees=True)
    solar = data[["sun_x", "sun_y", "sun_z"]].to_numpy()
    viewing = data[["obs_x", "obs_y", "obs_z"]].to_numpy()
    r, delta = np.linalg.norm(solar, axis=1), np.linalg.norm(viewing, axis=1)
    geometry = (ecliptic_to_icrs.apply(solar / r[:, None]), ecliptic_to_icrs.apply(viewing / delta[:, None]))
    angle = np.arccos(np.clip(np.einsum("ij,ij->i", *geometry), -1, 1))
    design = np.column_stack([remove_zero_points(angle), remove_zero_points(5 * np.log10(r * delta))])
    zero_scan = np.zeros((len(data), 3))
    results = []
    for model in models.itertuples(index=False):
        predicted = np.concatenate([
            predict_template(model, surface, spin, time[sl], tuple(v[sl] for v in geometry), zero_scan[sl])[0]
            for sl in (slice(i, i + 128) for i in range(0, len(data), 128))
        ])
        difference = remove_zero_points(-2.5 * np.log10(data.flux.to_numpy()) - predicted)
        coefficients = estimate(design, difference, weight**-0.5, train)
        residual = difference - design @ coefficients
        held = ~train
        if return_points:
            observed = remove_zero_points(-2.5 * np.log10(data.flux.to_numpy()))
            results.append(data.loc[held, ["series", "season", "jd"]].assign(
                model=model.model, observed_mag=observed[held],
                predicted_mag=(observed-residual)[held], weight=weight[held]))
            continue
        results.append(dict(model=model.model, observations=int(held.sum()),
                            ground_weighted_rms_mag=np.sqrt(np.average(residual[held]**2, weights=weight[held]))))
    return pd.concat(results, ignore_index=True) if return_points else pd.DataFrame(results)
