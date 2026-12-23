# (7065) Fredschaaf

## Reading order

| Notebook | Question | Selected outputs under `results/` |
| --- | --- | --- |
| [1. DAMIT](damit_photometry.ipynb) | How does the brightness repeat change with survey selection and weighting? | `damit_weight_sensitivity.csv`, `damit_held_nights.csv` |
| [2. MPC](archive_photometry.ipynb) | Can the data distinguish two halves of a rotation? | In `archive_photometry/` see `period_search_4_to_100_h_minima.csv`, `fold_model_comparison.csv` and `mpc_season_scores.csv` |
| [Gaia DR4 photometry](gaia_photometry.ipynb) | Which rotation periods fit Gaia G as the viewing geometry changes? | In `gaia_photometry/` see `minima.csv`, `rotation.pdf` and `phase_fold.csv` |
| [3. Archived Gaia O−C](gaia_dr4_liberato.ipynb) | Which sinusoid best fits the September 2015 window? | `gaia_transits.csv`, `gaia_dr4_september_2015_fits.csv` |
| [4. Physical models](physical_models.ipynb) | How well do models fitted on other epochs predict September and the full arc? | In `physical_models/` see `article_model_scores.csv`, `september_held_out.pdf`, `september_component.csv` and `training_visit_influence.csv` |

## Reproduce the photometric checks

The Gaia photometry notebook ran under Python 3.14 with the versions in
[requirements-gaia.txt](requirements-gaia.txt). From the repository root, run

```bash
python -m pip install -r requirements-gaia.txt
mkdir -p results/executed
export OPENBLAS_NUM_THREADS=1
python -m nbconvert --execute --to notebook --ExecutePreprocessor.timeout=600 --output-dir=results/executed gaia_photometry.ipynb
```

The only required project files besides the notebook and dependencies are
[the DR4 observation table](data/dr4_7065_observation-result.vot) and
[the helper module](src/gaia_photometry.py). The notebook checks the snapshot
hash and uses one G magnitude per transit. It reconstructs approximate geometry
from the observed directions, distances inferred from the magnitude reduction
and Gaia positions. The archive query is below.

The [transit CSV](data/gaia_photometry.csv) is derived from the DR4 table
(ESA/Gaia/DPAC, [credits](https://www.cosmos.esa.int/web/gaia-users/credits),
[CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/)).
We group 627 CCD rows by `transit_id` and omit one of 78 transits without
a reduced magnitude. Read IDs as integers or strings. `epoch_tcb_days` is
the median reception epoch in TCB days since JD 2455197.5. `g_mag` and
`g_mag_reduced` are the archive G and distance-reduced G magnitudes.
`formal_mag` is the propagated flux uncertainty in magnitudes.

The notebook regenerates the CSV under `results/gaia_photometry/`. Check it with
`cmp data/gaia_photometry.csv results/gaia_photometry/gaia_photometry.csv`.
In that directory, `full_arc.pdf` shows the observations and `rotation.pdf`
shows the search. `minima.csv` lists periods in hours and trial equatorial
pole coordinates in degrees. The two lowest minima under half-turn symmetry
are near 48.4951 and 48.5536 h. `phase_fold.pdf` and `phase_fold.csv` show
the fold relative to the Sun–Gaia bisector, with phases in cycles and
emission times in JD (TDB).

The MPC notebook uses the same Python 3.14 environment and dependency versions
as the Gaia photometry notebook above. Run the following from the repository root.

```bash
python -m pip install -r requirements-gaia.txt
mkdir -p results/executed
export OPENBLAS_NUM_THREADS=1
python -m nbconvert --execute --to notebook --ExecutePreprocessor.timeout=600 --output-dir=results/executed archive_photometry.ipynb
```

The MPC notebook retains the 4–100 h time-only search. Sections 6–7 use
[src/mpc_view.py](src/mpc_view.py) and [src/mpc_aliases.py](src/mpc_aliases.py)
for a restricted 47.6–49.4 h comparison. See `results/mpc_view/comparison.csv`
and `survey_check.csv` for seasonal predictions and competing minima.
The notebook writes the period search and folds to
`results/archive_photometry/archive_period_search_4_to_100_h.pdf` and
`results/archive_photometry/archive_phase_folds.pdf` (night resampling seed 7065).
The figure in `results/mpc_view/mpc_view.pdf` compares predictions for 2,226
withheld measurements and the two local fits. The weighted prediction RMS
falls from 0.19728 to 0.09965 mag with viewing geometry. In the restricted
search the full MPC sample favours 48.5547 h over 48.4951 h. The ordering
reverses for the night-weighted ATLAS subset. Each fit assumes half-turn
symmetry in the viewing model. No Gaia magnitudes enter the MPC sample.

## Inputs and optional reconstruction

* [DAMIT light curves](https://damit.cuni.cz/projects/damit/LightCurves/exportAllForAsteroid/13081/json/A13081.lc.json)
  and [file conventions](https://damit.cuni.cz/pages/documentation).
  Shapes and poles from [Ďurech and Hanuš (2026)](https://arxiv.org/abs/2610.06082).
  Series identification and uncertainties are documented in notebook 1.
* [MPC observations API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/get-obs/)
  with payload `{"desigs":["7065"],"output_format":["XML"]}`. The
  [snapshot](data/archive_photometry/mpc_7065_ades_2026-12-11.json.gz)
  yields 4,560 native-band magnitudes. The [manifest](data/archive_photometry/provenance.json)
  records the input hashes and the 1,348 matched DAMIT epochs.
* [Gaia ESA Archive](https://gea.esac.esa.int/archive/), ESA/Gaia/DPAC,
  [data terms](https://www.cosmos.esa.int/web/gaia-users/license).
  The three VOTables contain their ADQL queries. In order these give the
  observation, detection and source files.

```sql
SELECT obs.*, src.number_mp
FROM gaiadr4.sso_observation AS obs
JOIN gaiadr4.sso_source AS src ON obs.source_id = src.source_id
WHERE src.number_mp = 7065 AND src.type = 3
ORDER BY obs.epoch
```

```sql
SELECT * FROM gaiadr4.astrometric_satellite_detections
WHERE source_id = -4284896646
```

```sql
SELECT * FROM gaiadr4.sso_source
WHERE number_mp = 7065 AND type = 3
```

To rebuild the CSV and orbital arrays, place the two JPL kernels listed in
the manifest under `data/assist/`. These optional commands preserve the inputs.

```bash
python -m pip install assist==1.2.3 rebound==4.6.0
mkdir -p results/rebuilt
python src/prepare_archive_photometry.py --output results/rebuilt
python src/prepare_model_geometry.py --planets data/assist/linux_p1550p2650.440 \
  --asteroids data/assist/sb441-n16.bsp --output results/rebuilt/geometry.npz
python src/check_results.py --rebuilt
```

The archive reconstruction uses geocentric light time and TDB emission
epochs. ERFA can warn about early dates in the full historical export.
The weighted search starts in 2001. The Gaia reconstruction starts from
the DR4 state vector and uses the FPR scale convention in
[model_orbit.py](src/model_orbit.py) before refining each orbit. The MPC
propagation uses the DR4 state with TCB-to-TDB scaling alone. The full-arc
Gaia refit differs from the archived AL by 0.080 mas RMS.
