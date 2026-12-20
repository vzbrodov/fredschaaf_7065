"""Check the main notebook tables or an optional rebuild of the input caches."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def check_rebuilt():
    rebuilt = RESULTS / "rebuilt"
    pd.testing.assert_frame_equal(
        pd.read_csv(ROOT / "data/archive_photometry/mpc_photometry.csv"),
        pd.read_csv(rebuilt / "mpc_photometry.csv"), rtol=0, atol=1e-8,
    )
    with (np.load(ROOT / "data/gaia_dr4_model_geometry.npz") as provided,
          np.load(rebuilt / "geometry.npz") as computed):
        assert set(provided.files) == set(computed.files)
        for key in provided.files:
            if provided[key].dtype.kind in "biu":
                np.testing.assert_array_equal(computed[key], provided[key], err_msg=key)
            else:
                np.testing.assert_allclose(computed[key], provided[key], atol=1e-7, rtol=0, err_msg=key)


def check(values, expected, label, atol=5e-4):
    np.testing.assert_allclose(values, expected, rtol=0, atol=atol, err_msg=label)


def check_tables():
    ground = pd.read_csv(RESULTS / "damit_weight_sensitivity.csv")
    repeats = ground[ground.weights.eq("Equal nights")].set_index("sample").brightness_repeat_h
    check(repeats.loc[["All DAMIT", "Ground", "Ground excluding ATLAS"]],
          [24.276565, 24.276652, 12.022318], "DAMIT repeats", atol=5e-6)

    mpc = RESULTS / "archive_photometry"
    minima = pd.read_csv(mpc / "period_search_4_to_100_h_minima.csv")
    peaks = minima[minima["rank"].eq(1)].set_index("harmonics").period_h
    check(peaks.loc[[1, 2]], [23.917627, 47.834689], "MPC minima", atol=5e-6)
    folds = pd.read_csv(mpc / "fold_model_comparison.csv").set_index("family")
    check(folds.loc[["48 h, even", "48 h"], "held_rms_mag"], [.201802, .197283], "MPC RMS")
    seasons = pd.read_csv(mpc / "mpc_season_scores.csv").groupby("family").sum(numeric_only=True)
    check(seasons.n, [2226, 2226], "MPC test counts")
    check(np.sqrt(seasons.score / seasons.weight), folds.loc[seasons.index, "held_rms_mag"],
          "MPC season aggregation", atol=1e-9)

    fits = pd.read_csv(RESULTS / "gaia_dr4_september_2015_fits.csv").set_index("fit")
    check(fits.loc["Best fit", ["period_h", "semiamplitude_mas"]], [47.73065, 1.91291], "AL fit")
    check(fits.loc["Fixed at 48.495 h", "chi2"] - fits.loc["Best fit", "chi2"], 3.53412, "AL gap")
    models = RESULTS / "physical_models"
    scores = pd.read_csv(models / "article_model_scores.csv").set_index(["test", "model"])
    for name, al, g in [("Uniform DAMIT 19758", 1.69592, .05486),
                        ("Displaced centre of mass", 1.31843, .05486),
                        ("Bright patch on DAMIT 19758", 1.70356, .04849),
                        ("Displaced centre of mass and bright patch", 1.31252, .04841),
                        ("Contact lobes (expanded search)", 1.71078, .08674)]:
        record = scores.loc["Four withheld blocks", name]
        check(record[["n_al", "n_g", "al_rms_mas", "g_rms_mag"]], [78, 77, al, g], name)
    ground_scores = pd.read_csv(models / "article_ground_scores.csv").set_index("model")
    check(ground_scores.loc[["Displaced centre of mass", "Bright patch on DAMIT 19758",
                             "Contact lobes (expanded search)"], "rms_mag"],
          [.163599, .164128, .164379], "Ground forecast", atol=5e-6)
    geometry = pd.read_csv(models / "gaia_geometry_scores.csv")
    alternate = geometry.query("test == 'Four withheld blocks' and damit_model == 19759")
    check(alternate.set_index("model").loc[["Uniform", "Equatorial displacement"], "held_al_rms_mas"],
          [1.98073, 2.43575], "Alternate pole and mesh")

    archive = pd.read_csv(RESULTS / "gaia_transits.csv").set_index("transit_id")
    window = pd.read_csv(models / "september_test_transits.csv").set_index("transit_id")
    start = archive.at[38268772286488863, "epoch_tcb"]
    epochs = archive.epoch_tcb[archive.epoch_tcb.between(start, start + 10)]
    np.testing.assert_array_equal(window.index, epochs.index)
    check(window.days, epochs - start, "September epochs", atol=1e-8)
    check(window.al_formal_sigma_mas, archive.loc[window.index, "al_formal_sigma_mas"],
          "September random transit errors", atol=1e-8)
    september = pd.read_csv(models / "september_component.csv").set_index("model")
    check(september.period_h, round(fits.loc["Best fit", "period_h"], 3), "September period", atol=1e-8)
    check(september.loc[["Point orbit", "Displaced centre of mass"], "semiamplitude_mas"],
          [2.20415, .77283], "September projection")
    influence = pd.read_csv(models / "training_visit_influence.csv").set_index(["test", "omitted"])
    check(influence.loc[("Four blocks", 1), "delta_mas"], .15364, "First visit")


def check_spins():
    trials = pd.read_csv(RESULTS / "physical_models/trial_spin_scores.csv")
    assert set(trials.test) == {"Four blocks", "Forward"}
    for test, group in trials.groupby("test"):
        assert len(group) == group.period_h.nunique() == 7
        for channel in ["al_rms_mas", "g_rms_mag"]:
            check(group.loc[group[channel].idxmin(), "period_h"], 48.495, f"{test} {channel}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--rebuilt", action="store_true", help="Compare rebuilt inputs only")
    options.add_argument("--spins", action="store_true", help="Check the optional seven-period test only")
    args = parser.parse_args()
    if args.rebuilt:
        check_rebuilt()
        print("Rebuilt inputs match.")
    elif args.spins:
        check_spins()
        print("Trial spin results match.")
    else:
        check_tables()
        print("Notebook results match.")
