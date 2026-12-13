"""Fit local and wider families of tangent spheroids on training transits."""
from itertools import product

import numpy as np
from scipy.constants import G
from scipy.stats import qmc

from physical_models import CONTACT_PERIODS, DIAMETER_KM
from surface_hypotheses import contact_pose, flattened_contact, spin_frame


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
    for seed in seeds.itertuples():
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
