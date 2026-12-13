"""Compare both published DAMIT shape and pole solutions on common Gaia splits.

Run `python src/geometry_check.py` from the repository root with the modelling
dependencies installed. This uses the published mesh, spin and scattering law
for each solution at the same 15.977 km volume-equivalent diameter.
"""

from pathlib import Path

from astropy.table import Table
import numpy as np
import pandas as pd

from physical_models import DIAMETER_KM, SHIFT, UNIFORM, fit_models, rms
from surface_hypotheses import read_damit_mesh, read_damit_spin


def compare_geometry(data, cache, spins, g, g_error, primary=None):
    """Return pooled held-out scores and per-fold fits for both DAMIT models."""
    forecasts, parameters = [], []
    for model_id, (lon, lat, period, *_) in spins.items():
        if model_id == 19758 and primary is not None:
            predictions, fits = primary
        else:
            triangles, surface = read_damit_mesh(data / "damit" / str(model_id), DIAMETER_KM)
            predictions, fits = fit_models(
                cache, spins, triangles, surface, g, g_error,
                single_body=(UNIFORM, SHIFT), contact=False, reference_model=model_id,
            )
        model_names = {f"Uniform DAMIT {model_id}": "Uniform", SHIFT: "Equatorial displacement"}
        predictions = predictions.assign(damit_model=model_id, model=predictions.model.map(model_names))
        fits = fits.assign(damit_model=model_id, model=fits.model.map(model_names),
                           pole_lon_deg=lon, pole_lat_deg=lat, period_h=period)
        forecasts.append(predictions)
        parameters.append(fits)

    predictions = pd.concat(forecasts, ignore_index=True)
    split_columns = ["test", "fold", "transit_id"]
    reference = predictions.query("damit_model == 19758 and model == 'Uniform'")
    for _, group in predictions.groupby(["damit_model", "model"], sort=False):
        pd.testing.assert_frame_equal(group[split_columns].reset_index(drop=True),
                                      reference[split_columns].reset_index(drop=True))
    geometry_columns = ["test", "damit_model", "model"]
    aggregations = dict(
        n_al=("al_residual_mas", "count"), n_g=("g_residual_mag", "count"),
        held_al_rms_mas=("al_residual_mas", rms),
        held_g_rms_mag=("g_residual_mag", lambda values: rms(values.dropna())),
    )
    fold_keys = [*geometry_columns, "fold"]
    fold_scores = predictions.groupby(fold_keys, sort=False).agg(**aggregations).reset_index()
    folds = pd.concat(parameters, ignore_index=True).merge(fold_scores, on=fold_keys, validate="1:1")
    folds["com_shift_km"] = folds["com_shift_km"].fillna(0.)
    scores = predictions.groupby(geometry_columns, sort=False).agg(**aggregations).reset_index()
    ranges = folds.groupby(geometry_columns, sort=False).agg(
        pole_lon_deg=("pole_lon_deg", "first"), pole_lat_deg=("pole_lat_deg", "first"),
        period_h=("period_h", "first"), com_shift_min_km=("com_shift_km", "min"),
        com_shift_max_km=("com_shift_km", "max"),
        min_density_contrast_low=("min_density_contrast", "min"),
        min_density_contrast_high=("min_density_contrast", "max"),
    ).reset_index()
    scores = scores.merge(ranges, on=geometry_columns, validate="1:1")
    baseline = scores.query("model == 'Uniform'").set_index(["test", "damit_model"])["held_al_rms_mas"]
    scores["uniform_al_rms_mas"] = baseline.reindex(scores.set_index(["test", "damit_model"]).index).to_numpy()
    order = ["test", "damit_model", "model"]
    return (scores.sort_values(order, ignore_index=True),
            folds.sort_values([*order, "fold"], ignore_index=True))


def write_tables(scores, folds, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("scores", scores), ("folds", folds)):
        table.to_csv(output / f"gaia_geometry_{name}.csv", index=False, float_format="%.9g")


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    with np.load(data / "gaia_dr4_model_geometry.npz", allow_pickle=False) as saved:
        cache = dict(saved)
    archive = Table.read(data / "dr4_7065_observation-result.vot", use_names_over_ids=True).to_pandas()
    photometry = archive.groupby("transit_id")[["g_mag_reduced", "g_flux", "g_flux_error"]].first()
    photometry = photometry.loc[cache["transit_id"]]
    g_error = 2.5 / np.log(10) * (photometry.g_flux_error / photometry.g_flux).to_numpy()
    spins = {model: read_damit_spin(data / "damit" / str(model) / "spin.txt") for model in (19758, 19759)}
    scores, folds = compare_geometry(data, cache, spins, photometry.g_mag_reduced.to_numpy(), g_error)
    write_tables(scores, folds, root / "results" / "physical_models")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
