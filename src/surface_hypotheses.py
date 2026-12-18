"""Reflected flux and along-scan photocentre for Fredschaaf."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation


DIAMETER_KM = 15.977  # Assumed volume-equivalent diameter for all templates.


def read_damit_spin(path):
    """Read the DAMIT pole, period, epoch, initial phase and Lambert coefficient."""
    spin_line, epoch_line, scattering_line = path.read_text().splitlines()
    return (*map(float, f"{spin_line} {epoch_line}".split()), float(scattering_line.split()[0]))


def read_damit_mesh(directory, diameter):
    """Read the DAMIT triangular OBJ mesh centred by volume in km."""
    lines = [line.split() for line in (directory / "shape.obj").read_text().splitlines()]
    vertices = np.array([[float(x) for x in line[1:]] for line in lines if line and line[0] == "v"])
    faces = np.array([[int(i.split("/")[0]) - 1 for i in line[1:]]
                      for line in lines if line and line[0] == "f"])
    triangles = vertices[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    signed = np.einsum("ni,ni->n", a, np.cross(b, c)) / 6
    volume = signed.sum()
    if volume <= 0:
        raise ValueError(f"The mesh in {directory} needs consistent outward face winding")
    centroid = signed @ triangles.sum(axis=1) / (4 * volume)
    scale = np.cbrt(np.pi * diameter**3 / (6 * volume))
    triangles = ((vertices - centroid) * scale)[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    area_vectors = np.cross(b - a, c - a)
    double_areas = np.linalg.norm(area_vectors, axis=1)
    surface = triangles.mean(axis=1), area_vectors / double_areas[:, None], double_areas / 2
    return triangles, surface


def spin_frame(lon, lat):
    """Rotate body-frame coordinates to equatorial J2000/ICRS axes."""
    return (Rotation.from_euler("x", 23.439291111, degrees=True)
            * Rotation.from_euler("z", lon, degrees=True)
            * Rotation.from_euler("y", 90 - lat, degrees=True))


def sphere_directions(count):
    """Sample equal-area directions on a unit sphere."""
    i = np.arange(count)
    z = 1 - 2 * (i + .5) / count
    azimuth = np.pi * (3 - np.sqrt(5)) * i
    radial = np.sqrt(1 - z**2)
    return np.column_stack((radial * np.cos(azimuth), radial * np.sin(azimuth), z))


@lru_cache(maxsize=None)
def lobe_normals(count):
    """Pair each facet normal with its copy half a turn away."""
    normals = sphere_directions(count // 2)
    return np.vstack((normals, normals * [-1, -1, 1]))


def scattering(solar_dot, observer_dot, lambert):
    solar = np.maximum(solar_dot, 0)
    observer = np.maximum(observer_dot, 0)
    product = solar * observer
    total = solar + observer
    return np.divide(product, total, out=np.zeros_like(product), where=total > 0) + lambert * product


def uniform_surface(surface, pose, geometry, projection, lambert):
    """Calculate per-CCD flux, AL photocentre and projection of a body-frame offset."""
    centres, normals, areas = surface
    sun, observer = (pose.inv().apply(vector) for vector in geometry)
    weights = scattering(sun @ normals.T, observer @ normals.T, lambert) * areas
    flux = weights.sum(axis=1)
    along_scan = pose.inv().apply(projection)
    photocentre = np.sum((weights @ centres) * along_scan, axis=1) / flux
    return flux, photocentre, along_scan[:, :2]


def bright_patch_predictions(surface, pose, geometry, projection, average, lambert,
                             angular_radii, patch_centres, reflectance_ratios):
    """Yield transit-level G and AL predictions for positive reflectance patches."""
    centres, normals, areas = surface
    sun, observer = (pose.inv().apply(vector) for vector in geometry)
    along_scan = pose.inv().apply(projection)
    weights = scattering(sun @ normals.T, observer @ normals.T, lambert) * areas
    moment = weights * (along_scan @ centres.T)
    flux, projected_moment = weights.sum(axis=1), moment.sum(axis=1)
    radial = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    alignment = radial @ patch_centres.T
    for radius in angular_radii:
        mask = (alignment >= np.cos(np.deg2rad(radius))).astype(float)
        patch_flux, patch_moment = weights @ mask, moment @ mask
        for ratio in reflectance_ratios:
            extra = ratio - 1
            fitted_flux = flux[:, None] + extra * patch_flux
            fitted_moment = projected_moment[:, None] + extra * patch_moment
            photocentre = fitted_moment / fitted_flux
            if average is not None:
                fitted_flux, photocentre = average @ fitted_flux, average @ photocentre
            yield radius, ratio, -2.5 * np.log10(fitted_flux), photocentre


def contact_pose(pole, period, phase_deg, emission, epoch, spin_frame):
    angle = phase_deg + 360 * (emission - epoch) * 24 / period
    return spin_frame(*pole) * Rotation.from_euler('z', angle[:, None], degrees=True)


def tangent_lobes(diameter, radius_ratio):
    primary = diameter / 2 / np.cbrt(1 + radius_ratio**3)
    radii = np.array([primary, radius_ratio * primary])
    mass_fraction = radius_ratio**3 / (1 + radius_ratio**3)
    return radii, radii.sum() * np.array([-mass_fraction, 1 - mass_fraction])


def contact_predictions(pose, geometry, projection, average, diameter, lambert,
                        radius_ratios, reflectance_ratios, facets):
    """Render tangent spheres including mutual occultation and shadow."""
    sun, observer = (pose.inv().apply(vector) for vector in geometry)
    along_scan = pose.inv().apply(projection)
    normals = lobe_normals(facets)
    sun_dot, observer_dot = sun @ normals.T, observer @ normals.T
    base = scattering(sun_dot, observer_dot, lambert)
    scan_dot = along_scan @ normals.T
    for radius_ratio in radius_ratios:
        radii, centres = tangent_lobes(diameter, radius_ratio)
        flux, projected_moments = [], []
        for lobe, radius in enumerate(radii):
            separation = centres[1-lobe] - centres[lobe]
            distance2 = separation**2 + radius**2 - 2 * separation * radius * normals[:, 0]
            other_radius2 = radii[1-lobe]**2
            sun_forward = separation * sun[:, 0, None] - radius * sun_dot
            view_forward = separation * observer[:, 0, None] - radius * observer_dot
            shadow = (sun_forward > 0) & (distance2 - sun_forward**2 < other_radius2)
            occulted = (view_forward > 0) & (distance2 - view_forward**2 < other_radius2)
            weight = base * ~(shadow | occulted) * (4 * np.pi * radius**2 / facets)
            flux.append(weight.sum(axis=1))
            projected_position = radius * scan_dot + centres[lobe] * along_scan[:, 0, None]
            projected_moments.append(np.sum(weight * projected_position, axis=1))
        ratios = np.asarray(reflectance_ratios)[None, :]
        total_flux = flux[0][:, None] + ratios * flux[1][:, None]
        total_moment = projected_moments[0][:, None] + ratios * projected_moments[1][:, None]
        assert np.all(total_flux > 0)
        photocentre = total_moment / total_flux
        if average is not None:
            total_flux, photocentre = average @ total_flux, average @ photocentre
        yield radius_ratio, -2.5 * np.log10(total_flux), photocentre


def contact_density_floor(radius_ratio, period_h):
    """Density in kg/m³ required to keep two equal-density lobes in compressive contact."""
    from astropy.constants import G

    angular_speed = 2 * np.pi / (period_h * 3600)
    return 3 * angular_speed**2 * (1 + radius_ratio)**3 / (
        4 * np.pi * G.value * (1 + radius_ratio**3)
    )


def flattened_contact(pose, geometry, scan, average, diameter, lambert,
                      radius_ratio, reflectance_ratio, thickness, facets=1024):
    """Two tangent, coaxial oblate spheroids with c/a=thickness and fixed volume."""
    sun, view = (pose.inv().apply(v) for v in geometry)
    scan = pose.inv().apply(scan)
    # In these scaled coordinates both surfaces are spheres. det(stretch)=1.
    stretch = np.array([1., 1., thickness]) / np.cbrt(thickness)
    directions = lobe_normals(facets)
    area_vector = directions / stretch
    area = np.linalg.norm(area_vector, axis=1)
    normals = area_vector / area[:, None]
    light = scattering(sun @ normals.T, view @ normals.T, lambert)
    radii, centres = tangent_lobes(diameter, radius_ratio)
    flux = np.zeros(len(scan))
    moment = np.zeros(len(scan))
    for i, radius in enumerate(radii):
        points = radius * directions
        points[:, 0] += centres[i]
        delta = -points.copy()
        delta[:, 0] += centres[1-i]
        visible = np.ones_like(light, dtype=bool)
        for ray in (sun, view):
            scaled = ray / stretch
            scaled /= np.linalg.norm(scaled, axis=1)[:, None]
            forward = scaled @ delta.T
            impact2 = np.sum(delta**2, axis=1) - forward**2
            visible &= ~((forward > 0) & (impact2 < radii[1-i]**2))
        weights = light * visible * area * (4*np.pi*radius**2/facets)
        weights *= (1., reflectance_ratio)[i]
        flux += weights.sum(axis=1)
        moment += (weights * (scan @ (points * stretch).T)).sum(axis=1)
    al = moment / flux
    if average is not None:
        flux, al = average @ flux, average @ al
    return -2.5*np.log10(flux), al
