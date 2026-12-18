"""Fit local and wider families of tangent spheroids on training transits."""
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.constants import G
from scipy.stats import qmc

from surface_hypotheses import (
    DIAMETER_KM, contact_density_floor, contact_pose, contact_predictions,
    flattened_contact, spin_frame,
)


CONTACT_PERIODS = (48.495, 95.085, 96.990)


def compression_density(q, thickness, period, seed, power=18):
    """Balance net mutual gravity and centrifugal force for two homogeneous lobes."""
    u = qmc.Sobol(6, scramble=True, seed=seed).random_base2(power)

    def volume_points(sample):
        radial = sample[:, 0] ** (1/3)
        z = 2 * sample[:, 1] - 1
        az = 2 * np.pi * sample[:, 2]
        xy = np.sqrt(1 - z*z)
        return radial[:, None] * np.column_stack((xy*np.cos(az), xy*np.sin(az), thickness*z))

    # Length unit is the primary equatorial radius. Its value cancels.
    delta = q * volume_points(u[:, 3:]) - volume_points(u[:, :3])
    separation = 1 + q
    delta[:, 0] += separation
    gravity_kernel = np.mean(delta[:, 0] / np.linalg.norm(delta, axis=1)**3)
    total_volume = 4*np.pi/3 * thickness * (1 + q**3)
    omega = 2*np.pi / (3600*period)
    return omega**2 * separation / (G * total_volume * gravity_kernel)


def select_shape(seeds, spin, times, vectors, scan, weights, loss):
    """Coarse orientation/shape grid per period, then full-CCD reranking."""
    representative = weights.argmax(axis=1)
    short_vectors = tuple(v[representative] for v in vectors)
    identity = np.eye(len(weights))

    def render(params, full):
        period, lon, lat, phase, q, ratio, thickness = params
        pose = contact_pose((lon, lat), period, phase, times if full else times[representative],
                            spin[3], spin_frame)
        return flattened_contact(pose, vectors if full else short_vectors,
                                 scan if full else scan[representative], weights if full else identity,
                                 DIAMETER_KM, spin[-1], q, ratio, thickness, 2048 if full else 256)

    finalists = []
    for seed in seeds:
        trials = []
        for dl, db, dp, thickness in product((-20, 0, 20), (-15, 0, 15), (-15, 0, 15), (1., .85, .70, .55)):
            params = (seed.period_h, (seed.pole_lon_deg + dl) % 360,
                      np.clip(seed.pole_lat_deg + db, -90, 90), (seed.phase_deg + dp) % 360,
                      seed.radius_ratio, seed.reflectance_ratio, thickness)
            mag, al = render(params, False)
            trials.append((loss(mag[:, None], al[:, None])[0], params))
        finalists.extend(p for _, p in sorted(trials)[:4])
        for thickness in (1., .85, .70, .55):
            finalists.append((seed.period_h, seed.pole_lon_deg, seed.pole_lat_deg, seed.phase_deg,
                              seed.radius_ratio, seed.reflectance_ratio, thickness))
    ranked = []
    for params in sorted(set(finalists)):
        mag, al = render(params, True)
        ranked.append((loss(mag[:, None], al[:, None])[0], params, mag, al))
    return min(ranked, key=lambda trial: trial[0])


def select_expanded_shape(incumbent, spin, times, vectors, scan, weights, loss, *, power=11, seed=706512):
    """Search global orientations and lobe ratios, preserving the local fit as a candidate."""
    representative = weights.argmax(axis=1)
    short_vectors = tuple(v[representative] for v in vectors)
    identity = np.eye(len(weights))

    def render(period, params, full):
        lon, lat, phase, ratio, reflectance, thickness = params
        pose = contact_pose((lon, lat), period, phase, times if full else times[representative],
                            spin[3], spin_frame)
        return flattened_contact(pose, vectors if full else short_vectors,
                                 scan if full else scan[representative], weights if full else identity,
                                 DIAMETER_KM, spin[-1], ratio, reflectance, thickness,
                                 2048 if full else 192)

    def score(predictions):
        mag, al = predictions
        return loss(mag[:, None], al[:, None])[0]

    ranked = [incumbent]
    for period_id, period in enumerate(CONTACT_PERIODS):
        u = qmc.Sobol(6, scramble=True, seed=seed + period_id).random_base2(power)
        points = np.column_stack([360*u[:, 0], np.rad2deg(np.arcsin(2*u[:, 1]-1)),
                                  360*u[:, 2], .4 + .6*u[:, 3],
                                  np.exp(np.log(.4) + u[:, 4]*np.log(2.5/.4)), .45 + .55*u[:, 5]])
        coarse = sorted((score(render(period, p, False)), tuple(p)) for p in points)
        finalists = [p for _, p in coarse[:8]]
        for centre_id, centre in enumerate(finalists[:4]):
            local = qmc.Sobol(6, scramble=True, seed=seed+period_id*4+centre_id).random_base2(6)
            local = np.asarray(centre) + (2*local-1)*[15, 12, 20, .15, .30, .15]
            local[:, [0, 2]] %= 360
            local[:, [1, 3, 4, 5]] = np.clip(local[:, [1, 3, 4, 5]],
                                            [-90, .4, .4, .45], [90, 1, 2.5, 1])
            finalists.extend(p for _, p in sorted((score(render(period, p, False)), tuple(p))
                                                  for p in local)[:2])
        for params in finalists:
            mag, al = render(period, params, True)
            ranked.append((score((mag, al)), (period, *params), mag, al))
    return min(ranked, key=lambda trial: trial[0])


def sphere_seed(period, poles, spin, emission, geometry, scan, average, loss):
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
                yield scores[k], pole, phase, q, k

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
    _, pole, phase, q, k = min(
        evaluate(final_grid, 2048, emission, geometry, scan, average), key=lambda item: item[0],
    )
    return SimpleNamespace(period_h=period, pole_lon_deg=pole[0], pole_lat_deg=pole[1],
                           phase_deg=phase, radius_ratio=q, reflectance_ratio=ratios[k])


def check_contact_geometry(geometry, spin):
    """Check half-turn symmetry, spherical rendering and the analytic density limit."""
    # Geometry check: two equal, equally reflecting spheres repeat after a half turn.
    lon, lat, period, epoch, _, lambert = spin
    sample = slice(0, 12)
    times = geometry["emission_jd_tdb"][0, sample]
    directions = geometry["sunward"][0, sample], geometry["observerward"][0, sample]
    scan = geometry["scan_mas_per_km"][0, sample]
    symmetric = []
    for phase in (0., 180.):
        pose = contact_pose((lon, lat), period, phase, times, epoch, spin_frame)
        _, magnitude, al = next(contact_predictions(
            pose, directions, scan, None, DIAMETER_KM, lambert, (1.,), (1.,), 256,
        ))
        symmetric.append(np.column_stack([magnitude, al]))
    np.testing.assert_allclose(symmetric[0], symmetric[1], atol=1e-10)

    # The spheroid solver must recover the sphere solver at c/a = 1.
    for q, ratio in ((1., 1.), (.9, 1.), (.6, 1.55)):
        _, magnitude, al = next(contact_predictions(
            pose, directions, scan, None, DIAMETER_KM, lambert, (q,), (ratio,), 256,
        ))
        sphere_limit = flattened_contact(
            pose, directions, scan, None, DIAMETER_KM, lambert, q, ratio, 1., 256,
        )
        np.testing.assert_allclose((magnitude.ravel(), al.ravel()), sphere_limit, atol=1e-12)
    assert np.isclose(compression_density(.8, 1., period, 7065),
                      contact_density_floor(.8, period), rtol=.01)


def select_contact(spins, times, vectors, scan, weights, loss):
    """Select one tangent-lobe model using the fold's joint training loss."""
    poles = [(lon, lat + change) for lon, lat, *_ in spins.values() for change in (0., -20., 20.)]
    inputs = spins[19758], times, vectors, scan, weights, loss
    seeds = [sphere_seed(period, poles, *inputs) for period in CONTACT_PERIODS]
    local = select_shape(seeds, *inputs)
    score, fitted, mag, al = select_expanded_shape(local, *inputs)
    assert score <= local[0]
    period, lon, lat, phase, q, ratio, thickness = fitted
    floors = [compression_density(q, thickness, period, seed) for seed in range(7065, 7069)]
    details = dict(period_h=period, pole_lon_deg=lon, pole_lat_deg=lat, phase_deg=phase,
                   radius_ratio=q, reflectance_ratio=ratio, c_over_a=thickness,
                   density_floor_kg_m3=np.mean(floors), integration_sd_kg_m3=np.std(floors, ddof=1))
    return mag, al, details
