"""Publication figures for the pre-2018 Gaia training solutions."""
from itertools import combinations

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import pandas as pd

from mass_centre import cells_for_mesh, minimum_contrast
from physical_models import CONTACT, DIAMETER_KM, SHIFT, SPOT, UNIFORM
from surface_hypotheses import read_damit_mesh, tangent_lobes


def equatorial_section(cells, density):
    """Intersect constant-density tetrahedra with the equatorial plane."""
    polygons, values = [], []
    for cell, value in zip(cells, density, strict=True):
        points = list(cell[cell[:, 2] == 0, :2])
        for a, b in combinations(cell, 2):
            if a[2] * b[2] < 0:
                points.append((a + (b-a)*a[2]/(a[2]-b[2]))[:2])
        if len(points) >= 3:
            xy = np.array(points)
            dx, dy = (xy - xy.mean(axis=0)).T
            polygons.append(xy[np.argsort(np.arctan2(dy, dx))])
            values.append(value)
    return polygons, values


def camera(lon, lat):
    lon, lat = np.deg2rad([lon, lat])
    direction = np.array([np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)])
    right = np.array([-np.sin(lon), np.cos(lon), 0.])
    up = np.cross(direction, right)
    return direction, right, up


def draw_damit_views(root):
    """Show both published meshes along the six body axes at one scale."""
    out = root / 'results/physical_models'
    viewpoints = (
        ('+x', 0, 0), ('−x', 180, 0),
        ('+y', 90, 0), ('−y', 270, 0),
        ('+z', 0, 90), ('−z', 0, -90),
    )
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.3), layout='constrained')
    for row, model in zip(axes, (19758, 19759), strict=True):
        mesh, (centres, normals, _) = read_damit_mesh(
            root / 'data/damit' / str(model), DIAMETER_KM
        )
        for ax, (label, lon, lat) in zip(row, viewpoints, strict=True):
            view, right, up = camera(lon, lat)
            ax.set(aspect='equal', xlim=(-12, 12), ylim=(-12, 12))
            ax.set_title(f'DAMIT {model} · {label}', fontsize=9)
            ax.axis('off')
            visible = np.flatnonzero(normals @ view > 0)
            indices = visible[np.argsort(centres[visible] @ view)]
            light = .8 * view - .35 * right + .48 * up
            shade = .29 + .71 * np.maximum(normals[indices] @ light, 0)
            colours = shade[:, None] * np.array([.52, .62, .68])
            projection = np.column_stack((right, up))
            ax.add_collection(PolyCollection(mesh[indices] @ projection, facecolors=colours,
                                             edgecolors='face', linewidths=.25))
    axes[1, 0].plot([-10, -5], [-10, -10], color='.15', lw=1.4)
    axes[1, 0].text(-7.5, -9.5, '5 km', ha='center', fontsize=8)
    save_prediction(fig, out, 'damit_body_views')


def draw_contact(ax, fit, lon, lat):
    """Shade the exact two spheroid surfaces using orthographic ray intersections."""
    view, right, up = camera(lon, lat)
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    x, y = np.meshgrid(np.linspace(xmin, xmax, 1000), np.linspace(ymin, ymax, 800))
    origin = x[..., None] * right + y[..., None] * up
    depth = np.full(x.shape, -np.inf)
    image = np.ones((*x.shape, 4))
    image[..., 3] = 0
    radii, centres = tangent_lobes(DIAMETER_KM, fit.radius_ratio)
    stretch = np.array([1, 1, fit.c_over_a]) / np.cbrt(fit.c_over_a)
    light = .8*view - .35*right + .48*up
    colour = np.array([.52, .62, .68])
    for radius, cx in zip(radii, centres, strict=True):
        axes = radius * stretch
        offset = (origin - [cx*stretch[0], 0, 0]) / axes
        ray = view / axes
        a = ray @ ray
        b = offset @ ray
        discriminant = b*b - a*(np.sum(offset**2, axis=-1)-1)
        near = (-b + np.sqrt(np.maximum(discriminant, 0))) / a
        visible = (discriminant >= 0) & (near > depth)
        depth[visible] = near[visible]
        normals = (offset[visible] + near[visible, None]*ray) / axes
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        shade = .29 + .71*np.maximum(normals @ light, 0)
        image[visible, :3] = shade[:, None]*colour
        image[visible, 3] = 1
    ax.imshow(image, extent=(xmin, xmax, ymin, ymax), origin='lower', interpolation='bilinear')


def draw_models(root):
    out = root / 'results/physical_models'
    fits = pd.read_csv(out / 'training_parameters.csv')
    fits = fits[fits.test == 'Forecast 2018–2019'].set_index('model')
    contact = fits.loc[CONTACT]
    mesh, (centres, normals, _) = read_damit_mesh(root / 'data/damit/19758', DIAMETER_KM)
    patch = fits.loc[SPOT]
    target = np.r_[fits.loc[SHIFT, ['com_x_km', 'com_y_km']].to_numpy(dtype=float), 0.]
    view, right, up = camera(patch.patch_lon_deg, patch.patch_lat_deg)
    projection = np.stack([right, up]).T
    facing = normals @ view
    visible = facing > 0
    on_patch = (centres @ view / np.linalg.norm(centres, axis=1)
                >= np.cos(np.deg2rad(patch.patch_radius_deg)))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), layout='constrained')
    titles = ['Displaced centre of mass', 'Bright surface patch',
              'Tangent spheroids, oblique view', 'Tangent spheroids, broadside']
    for i, (ax, title) in enumerate(zip(axes.flat, titles, strict=True)):
        ax.set(aspect='equal', xlim=(-18, 18), ylim=(-11, 11))
        ax.set_title(f'({chr(97+i)}) {title}', loc='left', fontsize=10)
        ax.axis('off')
        if i < 2:
            colours = np.tile([.52, .62, .68], (len(mesh), 1))
            if i == 1:
                colours[on_patch] = [1., .72, .30]
            light = .8*view - .35*right + .48*up
            colours *= (.29 + .71*np.maximum(normals @ light, 0))[:, None]
            ax.add_collection(PolyCollection(mesh[visible] @ projection, facecolors=colours[visible],
                                             edgecolors='face', linewidths=.3))
            if i == 0:
                ax.scatter(0, 0, marker='+', c='white', s=50, linewidths=1.5)
                ax.scatter(*(target @ projection), marker='D', facecolor='white',
                           edgecolor='black', s=28, linewidth=.7)
        else:
            lon, lat = (45, 35) if i == 2 else (90, 0)
            draw_contact(ax, contact, lon, lat)
    axes[0, 0].plot([-12.5, -7.5], [-9, -9], color='.15', lw=1.4)
    axes[0, 0].text(-10, -8.6, '5 km', ha='center', fontsize=8)
    save_prediction(fig, out, 'fitted_surfaces')
    draw_damit_views(root)

    cells = cells_for_mesh(mesh)
    recovered, contrast, _, density = minimum_contrast(cells, target, return_field=True)
    np.testing.assert_allclose(recovered, target, atol=1e-6)
    np.testing.assert_allclose(contrast, fits.loc[SHIFT, 'min_density_contrast'], rtol=1e-5)
    polygons, values = equatorial_section(cells, density)
    fig, ax = plt.subplots(figsize=(5.4, 4.2), layout='constrained')
    section = PolyCollection(polygons, array=np.asarray(values), cmap='viridis',
                             edgecolors='face', linewidths=.25, clim=(1, contrast))
    ax.add_collection(section)
    ax.autoscale()
    ax.set(aspect='equal', xlabel='Body-frame x (km)', ylabel='Body-frame y (km)')
    marker_style = dict(color='white', linewidths=1.4, zorder=3)
    ax.scatter(0, 0, marker='+', s=66, label='Volume centroid', **marker_style)
    ax.scatter(*target[:2], marker='D', s=34, color='white', edgecolor='black',
               label='Centre of mass', zorder=3)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2,
              facecolor='#d4d8db', fontsize=8)
    fig.colorbar(section, ax=ax, label=r'Relative density $\rho/\rho_{\min}$', shrink=.8)
    save_prediction(fig, out, 'damit_density_section')
    return contrast


def draw_predictions(out, ground, spin):
    from astropy.time import Time

    saved = pd.read_csv(out / 'gaia_withheld_predictions.csv')
    data = saved[saved.test == 'Four withheld blocks']
    styles = [(SHIFT, 'Displaced centre of mass', '#0072B2', 'o'),
              (CONTACT, 'Contact spheroids', '#D55E00', '^'),
              (SPOT, 'Bright surface patch', '#008266', 's')]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.7), sharex=True, sharey=True, layout='constrained')
    for ax, (model, title, colour, marker) in zip(axes, styles, strict=True):
        tab = data[data.model == model].sort_values('epoch_tcb_days')
        assert len(tab) == tab.transit_id.nunique() == 78
        dates = Time(2455197.5, tab.epoch_tcb_days.to_numpy(), format='jd', scale='tcb').utc.decimalyear
        obs, pred = tab.point_oc_mas, tab.al_prediction_mas
        ax.axhline(0, color='.75', lw=.6)
        ax.vlines(dates, obs, pred, color='.72', lw=.8)
        ax.scatter(dates, obs, s=14, facecolor='white', edgecolor='.15', linewidth=.7, label='Observed O–C')
        ax.scatter(dates, pred, s=11, color=colour, marker=marker, label='Prediction')
        ax.set_title(f'{title}     RMS = {np.sqrt(np.mean((obs-pred)**2)):.2f} mas', loc='left', fontsize=10)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(ncol=2, fontsize=8, frameon=False, loc='upper right')
    fig.supylabel('Along-scan O–C (mas)', fontsize=10)
    axes[-1].set_xlabel('Observation epoch (year, UTC)')
    save_prediction(fig, out, 'gaia_oc_models')

    # All panels use the same held-out observations and phase bins.
    tab = ground.copy()
    tab['phase'] = ((tab.jd-spin[3])*24/spin[2]) % 1
    tab['bin'] = np.floor(12*tab.phase).astype(int)
    observed = tab[tab.model == SHIFT]
    fit_phase = np.linspace(0, 1, 400)

    def harmonic_design(phase):
        angle = 2 * np.pi * np.asarray(phase)
        return np.column_stack((np.ones_like(angle), np.cos(angle), np.sin(angle),
                                np.cos(2 * angle), np.sin(2 * angle)))

    fit_weight = np.sqrt(observed.weight.to_numpy())
    coefficients = np.linalg.lstsq(harmonic_design(observed.phase) * fit_weight[:, None],
                                    observed.observed_mag.to_numpy() * fit_weight, rcond=None)[0]
    observed_fit = harmonic_design(fit_phase) @ coefficients
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharex=True, sharey=True, layout='constrained')
    for ax, (model, title, colour, marker) in zip(axes, styles, strict=True):
        rows = tab[tab.model == model]
        ax.scatter(rows.phase, rows.observed_mag, s=5, color='.58', alpha=.32, linewidth=0)
        ax.plot(fit_phase, observed_fit, '--', color='.25', lw=.95, label='Fit to observations')
        for _, group in rows.groupby('bin'):
            phase, obs, pred = np.average(group[['phase','observed_mag','predicted_mag']],
                                          axis=0, weights=group.weight)
            ax.plot([phase,phase], [obs,pred], color='.5', lw=.8)
            ax.scatter(phase, obs, s=23, facecolors='white', edgecolors='.15', linewidth=.8)
            ax.scatter(phase, pred, s=17, color=colour, marker=marker)
        rms = np.sqrt(np.average((rows.observed_mag-rows.predicted_mag)**2, weights=rows.weight))
        ax.set_title(f'{title}\nRMS = {rms:.3f} mag', fontsize=9)
        ax.set(xlim=(-.025,1.025), xticks=[0,.5,1])
        ax.spines[['top','right']].set_visible(False)
    axes[0].invert_yaxis()
    axes[0].set_ylabel('Relative magnitude')
    fig.supxlabel('Rotational phase (48.495 h)', fontsize=10)
    axes[0].scatter([],[],s=20,facecolor='white',edgecolor='.15',label='Observed bin mean')
    axes[0].scatter([],[],s=17,color='.25',label='Model bin mean')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False,fontsize=8)
    save_prediction(fig, out, 'ground_lightcurve_models')


def save_prediction(fig, out, name):
    for extension in ('pdf','png'):
        fig.savefig(out / f'{name}.{extension}', dpi=350, bbox_inches='tight')
    plt.close(fig)


def draw_september(out, residuals):
    """Show predictions at measured transit times without interpolating across visits."""
    visits = list(residuals.groupby("visit"))
    assert len(visits) == 2
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), sharex="col", sharey="row",
                             layout="constrained")
    for column, (_, block) in enumerate(visits):
        top, bottom = axes[:, column]
        t = block.days
        observed = block["Point orbit"]
        top.errorbar(t, observed, yerr=block.sigma_mas, fmt="o", ms=4, capsize=2,
                     color="#252525", ecolor="#aaaaaa", label="Point-orbit O−C")
        for model, label, colour, marker in [
            (UNIFORM, "Uniform", "#C56616", "s"), (SHIFT, "Displaced centre of mass", "#006A91", "^")
        ]:
            top.plot(t, observed - block[model], marker=marker, ms=5, lw=1.3,
                     color=colour, label=label)
            bottom.plot(t, block[model], marker=marker, ms=5, lw=1.3, color=colour)
        top.set_title(f"Visit {column + 1} · {len(block)} transits", fontsize=10)
        for ax in (top, bottom):
            ax.axhline(0, color=".72", lw=.7, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(x=.08, y=.1)
    axes[0, 0].set_ylabel("Along-scan O−C (mas)")
    axes[1, 0].set_ylabel("O−C minus prediction (mas)")
    fig.supxlabel("Days since the first September transit (TCB)", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
               ncol=3, frameon=False, fontsize=9)
    save_prediction(fig, out, "september_held_out")
