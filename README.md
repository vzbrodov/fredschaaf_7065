# (7065) Fredschaaf

## Photometry

[Notebook](damit_photometry.ipynb) for the DAMIT light curve of (7065) Fredschaaf. It fits all 2,292 measurements from nine series together, including Gaia series 50809. Each series has its own brightness zero point in each observing window. The brightness pattern repeats about every 24.28 h. The notebook shows the periodogram and compares the two halves of the folded light curve at twice that period.

Place the [DAMIT JSON export](https://damit.cuni.cz/pages/documentation) at `data/A13081.lc.json` and run the notebook from the repository root.

## Gaia DR4 along-scan residuals

[Gaia DR4 O−C notebook](gaia_dr4_liberato.ipynb) reads the archived CCD residuals, plots one O−C point per transit across the full arc, and searches for a period and semiamplitude in the September 2015 catalogue window. The best fit in the September 2015 window has a period of **47.73 h** and an along-scan semiamplitude of **1.91 mas**.

Open the notebook in Jupyter from the repository root and run all cells. Both Gaia VOTables are in `data/`. The period search code is in [src/liberato_gls.py](src/liberato_gls.py). The analysis was tested with Python 3.14, Astropy 8.0.1, NumPy 2.5.2, SciPy 1.18.0, pandas 3.0.5 and Matplotlib 3.11.1.

### Gaia data

The included `data/dr4_7065_observation-result.vot` was exported from the [Gaia ESA Archive](https://gea.esac.esa.int/archive/) using the following query.

```sql
SELECT obs.*, src.number_mp
FROM gaiadr4.sso_observation AS obs
JOIN gaiadr4.sso_source AS src ON obs.source_id = src.source_id
WHERE src.number_mp = 7065 AND src.type = 3
ORDER BY obs.epoch
```

The window start transit IDs and catalogue estimates are in `data/dr4_7065_satellite_detections.vot`.

```sql
SELECT *
FROM gaiadr4.astrometric_satellite_detections
WHERE source_id = -4284896646
```

Data credit goes to ESA/Gaia/DPAC. The two Gaia exports are distributed under [CC BY-NC 3.0 IGO](https://www.cosmos.esa.int/web/gaia-users/license)
