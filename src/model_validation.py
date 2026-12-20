"""Matched test scores, September residuals and training-visit sensitivity."""
import numpy as np
import pandas as pd

from liberato_gls import wls_fit
from physical_models import CONTACT, SHIFT, SHIFT_SPOT, SPOT, UNIFORM, estimate, rms
from surface_hypotheses import contact_pose, spin_frame, uniform_surface


def compare_models(fits, output):
    """Pool only matched test measurements, preserving predictions for every transit."""
    predictions = pd.concat([p for p, _ in fits], ignore_index=True)
    parameters = pd.concat([f for _, f in fits], ignore_index=True)
    assert set(predictions.model) == {UNIFORM, SHIFT, SPOT, SHIFT_SPOT, CONTACT}
    keys = ["test", "fold", "transit_id", "visit"]
    reference = predictions.loc[predictions.model.eq(UNIFORM)].set_index(keys)
    assert reference.index.is_unique
    for model, sample in predictions.groupby("model"):
        block = sample.set_index(keys)
        assert block.index.is_unique and block.index.equals(reference.index)
        np.testing.assert_allclose(block.point_oc_mas, reference.point_oc_mas)
        np.testing.assert_array_equal(block.g_residual_mag.isna(), reference.g_residual_mag.isna())
        if model == SHIFT:
            np.testing.assert_allclose(block.g_prediction_mag, reference.g_prediction_mag, atol=1e-12)
    scores = predictions.groupby(["test", "model"], sort=False).agg(
        n_al=("al_residual_mas", "count"), n_g=("g_residual_mag", "count"),
        al_rms_mas=("al_residual_mas", rms),
        g_rms_mag=("g_residual_mag", lambda values: rms(values.dropna())),
    )
    predictions.to_csv(output / "gaia_withheld_predictions.csv", index=False)
    parameters.to_csv(output / "training_parameters.csv", index=False)
    scores.to_csv(output / "article_model_scores.csv")
    return predictions, parameters, scores


def paired_visits(predictions, output, seed=706503, draws=5000):
    """Resample paired test visits with replacement at fixed fitted predictions."""
    rng = np.random.default_rng(seed)
    rows = []
    for test, sample in predictions.groupby("test", sort=False):
        comparisons = [(UNIFORM, name) for name in sample.model.unique() if name != UNIFORM]
        comparisons.append((SHIFT, SHIFT_SPOT))
        for reference, name in comparisons:
            baseline = sample.loc[sample.model.eq(reference)].set_index("transit_id")
            model = sample.loc[sample.model.eq(name)].set_index("transit_id").loc[baseline.index]
            for column, channel in (("al_residual_mas", "AL (mas)"), ("g_residual_mag", "G (mag)")):
                paired = pd.DataFrame({"visit": baseline.visit, "uniform_sq": baseline[column]**2,
                                       "model_sq": model[column]**2}).dropna()
                groups = paired.groupby("visit")
                counts = groups.size().to_numpy()
                old, new = groups[["uniform_sq", "model_sq"]].sum().to_numpy().T
                draw = rng.integers(len(counts), size=(draws, len(counts)))
                total = counts[draw].sum(axis=1)
                delta = np.sqrt(new[draw].sum(axis=1) / total) - np.sqrt(old[draw].sum(axis=1) / total)
                rows.append(dict(test=test, reference=reference, model=name, channel=channel,
                                 delta_rms=np.sqrt(new.sum() / counts.sum()) - np.sqrt(old.sum() / counts.sum()),
                                 lower=np.quantile(delta, .025), upper=np.quantile(delta, .975)))
    intervals = pd.DataFrame(rows)
    intervals.to_csv(output / 'article_paired_visit_intervals.csv', index=False)
    return intervals


def september_projection(geometry, predictions, output, period_h=47.731):
    """Fit the September harmonic with the archive search's random transit errors."""
    times = geometry["transit_tcb_days"]
    start = times[geometry["transit_id"] == 38268772286488863].item()
    window = (times >= start) & (times <= start + 10)
    assert window.sum() == 15 and geometry["held"][0, window].all()
    ids = geometry["transit_id"][window]
    sigma = geometry["al_formal_sigma_mas"][window]
    sample = predictions.query("test == 'Four withheld blocks' and fold == 1")
    blocks = {label: group.set_index("transit_id").loc[ids] for label, group in sample.groupby("model")}
    residuals = pd.DataFrame({"Point orbit": blocks[UNIFORM].point_oc_mas})
    for model in (UNIFORM, SHIFT, SPOT, SHIFT_SPOT, CONTACT):
        residuals[model] = blocks[model].al_residual_mas
    scores = []
    for name, values in residuals.items():
        fit = wls_fit(times[window], values.to_numpy(), sigma, 24 / period_h)
        scores.append(dict(model=name, period_h=period_h, rms_mas=rms(values),
                           semiamplitude_mas=fit["amplitude_mas"]))
    scores = pd.DataFrame(scores)
    residuals["days"] = times[window] - start
    # The plot retains the physical model's uncertainties, including the 1 mas floor.
    residuals["sigma_mas"] = np.hypot(geometry["al_sigma_mas"][window], 1.)
    residuals["al_formal_sigma_mas"] = sigma
    residuals["visit"] = geometry["visit"][window]
    residuals.to_csv(output / "september_test_transits.csv")
    scores.to_csv(output / "september_component.csv", index=False)
    return residuals, scores


def training_influence(cache, surface, spin):
    """Delete training visits at a fixed orbital linearization and pool test errors."""
    lon, lat, period, epoch, phase, lambert = spin
    visits = cache["visit"]
    sigma = np.hypot(cache["al_sigma_mas"], 1.)
    average = cache["ccd_weights"]
    rows = []
    for i, held in enumerate(cache["held"]):
        pose = contact_pose((lon, lat), period, phase, cache["emission_jd_tdb"][i], epoch, spin_frame)
        vectors = cache["sunward"][i], cache["observerward"][i]
        _, al, plane = uniform_surface(surface, pose, vectors, cache["scan_mas_per_km"][i], lambert)
        response = cache["point_oc_mas"][i] - average @ al
        orbit = cache["orbit_design_mas"][i]
        joint = np.column_stack([orbit, average @ plane])
        prior = np.column_stack([np.zeros((2, orbit.shape[1])), np.eye(2)])
        # In the fold where the omitted visit is a test visit, the training set is unchanged.
        candidates = visits if i < 4 else visits[~held]
        for omitted in [0, *np.unique(candidates)]:
            train = ~held & (visits != omitted)
            uniform = estimate(orbit, response, sigma, train)
            shifted = np.linalg.lstsq(
                np.vstack([joint[train] / sigma[train, None], prior]),
                np.r_[response[train] / sigma[train], 0., 0.], rcond=None,
            )[0]
            rows.append(dict(test="Four blocks" if i < 4 else "Forward", split=i + 1,
                             omitted=int(omitted), n=int(held.sum()),
                             uniform_ss=np.sum((response[held] - orbit[held] @ uniform)**2),
                             shift_ss=np.sum((response[held] - joint[held] @ shifted)**2)))
    folds = pd.DataFrame(rows)
    totals = folds.groupby(["test", "omitted"])[["n", "uniform_ss", "shift_ss"]].sum()
    scores = np.sqrt(totals[["uniform_ss", "shift_ss"]].div(totals.n, axis=0))
    scores.columns = ["uniform_mas", "shift_mas"]
    scores["delta_mas"] = scores.shift_mas - scores.uniform_mas
    return folds, scores.reset_index()
