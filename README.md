# (7065) Fredschaaf · Gaia DR4 astrometry and photometry

Can a single rotating body explain the Gaia along-scan (AL) residuals?
For DAMIT 19758, allowing an equatorial offset of the centre of mass
reduces the held-out AL RMS from **1.696 to 1.318 mas**. The offset leaves
the light curve unchanged. The result depends on the adopted pole and on
the first Gaia visit, and requires a large density contrast.

## Reading order

The notebooks include their figures and tables. Each runs independently
from the repository root using the supplied inputs.

| Notebook | Question | Selected outputs under `results/` |
| --- | --- | --- |
| [1. DAMIT](damit_photometry.ipynb) | How does the brightness repeat change with survey selection and weighting? | `damit_weight_sensitivity.csv`, `damit_held_nights.csv` |
| [2. MPC](archive_photometry.ipynb) | Can the data distinguish two halves of a rotation? | In `archive_photometry/` see `period_search_4_to_100_h_minima.csv`, `fold_model_comparison.csv` and `mpc_season_scores.csv` |
| [3. Archived Gaia O−C](gaia_dr4_liberato.ipynb) | Which sinusoid best fits the September 2015 window? | `gaia_transits.csv`, `gaia_dr4_september_2015_fits.csv` |
| [4. Physical models](physical_models.ipynb) | How well do models fitted on other epochs predict September and the full arc? | In `physical_models/` see `article_model_scores.csv`, `september_held_out.pdf`, `september_component.csv` and `training_visit_influence.csv` |

## How the periods enter the analysis

The photometric and astrometric searches use the observations without a
shape or pole. Each search selects its own period. The two photometric
archives overlap and share many measurements.

| Measurements | Free period | Fit |
| --- | ---: | --- |
| Ground DAMIT | 24.2767 h | One harmonic with equal night weights |
| MPC | 23.9176 h | One harmonic with 0.05 mag added in quadrature |
| MPC | 47.8347 h | Two harmonics with the same weights |
| September 2015 Gaia AL | 47.7307 h | Sinusoid and offset with random transit errors |

The two-harmonic MPC and Gaia minima differ by 6.2 minutes. Their proximity
suggests a timescale near two days. A brightness pattern can repeat twice
per rotation, and daily sampling can introduce aliases
([Gowanlock et al. 2024](https://doi.org/10.3847/1538-3881/ad6cdd)).
Omitting ATLAS moves the ground DAMIT peak to 12.0223 h. Allowing unequal
halves in the MPC fit reduces the withheld-season RMS from 0.202 to
0.197 mag. These tests leave the harmonic identification open.

The archived AL minimum has a semiamplitude of 1.913 mas. The 15 transits
span 4.326 days in two visits. Fixing the sinusoid at 48.495 h and refitting
its phase, amplitude and offset gives 1.854 mas and increases χ² by 3.53.
The short window and possible correlations within visits limit the period
inference.

For the physical predictions we adopt the **48.495 h sidereal period**
supplied with both [19758](data/damit/19758/spin.txt) and
[19759](data/damit/19759/spin.txt). The period, pole, mesh, reference epoch
and phase belong to the same photometric inversion. The published solutions
already use survey and Gaia DR3 brightness measurements. Our predictions
are conditional on those inputs. The optional phase-refit test below
examines the effect of changing the period at fixed shape and pole.

## What the physical predictions show

We recompute O−C using a point orbit fitted on each training set. All five
models use the same held-out observations, covering 78 AL and 77 reduced G
transits across four blocks. A separate 2018–2019 forecast overlaps these
blocks. The [validation code](src/model_validation.py) checks the transit
IDs, missing G values and point-orbit residuals before pooling the scores.

* All September 2015 transits belong to the first test block. We measure
  the remaining sinusoid at **47.731 h**, the rounded archived minimum,
  with 1 mas added in quadrature to the modelling errors. Its semiamplitude
  falls from 2.16 mas for the point orbit to 0.73 mas for the displaced
  body. The diagnostic frequency was selected on this window. The physical
  spin stays at 48.495 h. The recomputed orbit and the weights explain why
  the reference amplitude differs from the archived fit.
* The uniform and displaced bodies give the same four-block G RMS of
  0.0549 mag. A bright patch plus displacement gives 0.0484 mag and
  1.313 mas. Contact lobes give 0.0867 mag and 1.711 mas.
* The four 19758 offsets are 2.24–2.49 km at an assumed diameter of
  15.977 km. Minimum density ratios are 3.53–4.10. For 19759 a displacement
  worsens AL RMS from 1.981 to 2.436 mas. Omitting the first training visit
  at fixed orbital linearizations also reverses the 19758 comparison
  (1.990 versus 2.144 mas). The data allow a single-body explanation
  without uniquely identifying the interior.

## Reproduce

Tested with Python 3.14.10 on Linux. The prepared inputs are included.
No network, ephemeris download or earlier notebook output is needed after
installation. The MPC grids and the contact search can take several minutes.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-modeling.txt
sha256sum -c data/SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
  --ExecutePreprocessor.kernel_name=python3 --output-dir=results/executed \
  damit_photometry.ipynb archive_photometry.ipynb gaia_dr4_liberato.ipynb physical_models.ipynb
python src/check_results.py
```

Alternatively open a notebook in Jupyter with the environment above and
run all cells. Outputs under `results/` are local. The checker uses numerical
tolerances for the main tables. The notebooks and source modules specify the random seeds.
The split masks, CCD weights and visit IDs are in
`data/gaia_dr4_model_geometry.npz`. The physical notebook saves transit-level
predictions and training parameters. The photometry notebooks save night
assignments or season scores.

## Optional comparison of seven spin periods

```bash
python src/spin_check.py
python src/check_results.py --spins
```

The [script](src/spin_check.py) writes `trial_spin_predictions.csv` and
`trial_spin_scores.csv` under `results/physical_models/`. It uses the MPC
minima, the all-series DAMIT repeat and its double, the September AL
minimum, the published spin and the catalogue period. The trials in hours
are 23.917627, 24.276565, 47.730655, 47.834689, 48.495, 48.553129 and 95.085.

For each period and split we keep the 19758 mesh and pole fixed and refit
phase on the training transits. A 10° grid uses one representative CCD per
transit. We then evaluate offsets of ±6° in 2° steps around the best phase
and include the published phase, using all accepted CCDs. We refit the
orbit corrections, mass offset and photometric terms. The lowest RMS in
both channels occurs at 48.495 h (four blocks, 1.322 mas and 0.0488 mag).
The candidate list draws on the full datasets. This conditional comparison
does not give a confidence interval for the spin.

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
