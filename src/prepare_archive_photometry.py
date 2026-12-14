"""Build (7065) Fredschaaf native-band photometry from the frozen MPC snapshot."""

import argparse
import gzip
import hashlib
from io import StringIO
import json
from pathlib import Path
from xml.etree import ElementTree

from astropy import units as u
from astropy.constants import c
from astropy.table import Table
from astropy.time import Time
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FILES = DATA / "archive_photometry"

MPC_SERIES = {
    50801: ("ATLAS", ("T05", "T08", "M22", "W68"), "c"),
    50802: ("ATLAS", ("T05", "T08", "M22", "W68"), "o"),
    50803: ("Pan-STARRS", ("F51", "F52"), "w"),
    50804: ("ZTF", ("I41",), "g"),
    50805: ("ZTF", ("I41",), "r"),
    50806: ("Catalina", ("703",), "G"),
    50807: ("Mt. Lemmon", ("G96",), "G"),
}
MATCH_SECONDS = 5.0


def read_damit(path):
    frames = []
    for entry in json.loads(path.read_text()):
        curve = entry["LightCurve"]
        points = np.loadtxt(StringIO(curve["points"]), ndmin=2)
        observer_distance = np.linalg.norm(points[:, 5:8], axis=1)
        sun_distance = np.linalg.norm(points[:, 2:5], axis=1)
        distance_product = sun_distance * observer_distance
        phase_cosine = np.einsum("ij,ij->i", points[:, 2:5], points[:, 5:8]) / distance_product
        light_days = observer_distance / c.to_value(u.au / u.day)
        frames.append(pd.DataFrame({
            "series": int(curve["id"]),
            "point": np.arange(1, len(points) + 1),
            "damit_jd_corrected": points[:, 0],
            "damit_intensity": points[:, 1],
            "reception_jd": points[:, 0] + light_days,
            "distance_correction_mag": 5 * np.log10(distance_product),
            "solar_phase_deg": np.degrees(np.arccos(np.clip(phase_cosine, -1, 1))),
        }))
    return pd.concat(frames, ignore_index=True)


def read_mpc(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        payload = json.load(stream)[0]
    if payload.get("XML"):
        root = ElementTree.fromstring(payload["XML"])
        rows = [{field.tag: field.text for field in record} for record in root.iter("optical")]
    else:
        rows = payload["ADES_DF"]
    data = pd.DataFrame(rows)
    data.columns = data.columns.str.lower()
    data = data.loc[data["permid"].astype(str).eq("7065") & data["obstime"].notna()].copy()
    data["archive_jd"] = Time(data["obstime"].str.rstrip("Z").to_list(), format="isot", scale="utc").jd
    data["archive_mag"] = pd.to_numeric(data["mag"], errors="coerce")
    data["sigma_mag"] = pd.to_numeric(data["rmsmag"], errors="coerce")
    data["archive_id"] = data["obsid"]
    data["band"] = data["band"].replace({"Ac": "c", "Ao": "o", "Pw": "w"})
    return data


GAIA_TCB_REFERENCE_JD = 2455197.5
LB = 1.550519768e-8


def body_position(ephem, name, times):
    return np.array([ephem.get_particle(name, float(time)).xyz for time in times])


def geometry(jd, source_path, planets, asteroids):
    import assist
    import rebound

    source = Table.read(source_path)[0]
    ephem = assist.Ephem(str(planets), str(asteroids))
    epoch = Time(GAIA_TCB_REFERENCE_JD, source["epoch_state_vector"], format="jd",
                 scale="tcb").tdb.jd - ephem.jd_ref
    state = np.asarray(source["h_state_vector"]).copy()
    state[:3] *= 1 - LB
    sun = ephem.get_particle("Sun", float(epoch))
    initial = state + np.array([*sun.xyz, *sun.vxyz])
    time = Time(jd, format="jd", scale="utc").tdb.jd - ephem.jd_ref
    earth = body_position(ephem, "Earth", time)

    def positions(epochs):
        result = np.empty_like(earth)
        left = np.flatnonzero(epochs < epoch)
        right = np.flatnonzero(epochs >= epoch)
        for indices in (left[np.argsort(epochs[left])[::-1]], right[np.argsort(epochs[right])]):
            if not len(indices):
                continue
            simulation = rebound.Simulation()
            simulation.t = epoch
            simulation.add(x=initial[0], y=initial[1], z=initial[2],
                           vx=initial[3], vy=initial[4], vz=initial[5])
            extras = assist.Extras(simulation, ephem)
            for index in indices:
                extras.integrate_or_interpolate(float(epochs[index]))
                result[index] = simulation.particles[0].xyz
        return result

    emission = time.copy()
    for _ in range(3):
        asteroid = positions(emission)
        emission = time - np.linalg.norm(earth - asteroid, axis=1) / ephem.c_AU_per_day
    toward_observer = earth - asteroid
    toward_sun = body_position(ephem, "Sun", emission) - asteroid
    delta = np.linalg.norm(toward_observer, axis=1)
    radius = np.linalg.norm(toward_sun, axis=1)
    sun_unit = toward_sun / radius[:, None]
    observer_unit = toward_observer / delta[:, None]
    phase = np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i", sun_unit, observer_unit), -1, 1)))
    return emission + ephem.jd_ref, radius, delta, phase, sun_unit, observer_unit



def match_damit(mpc, curves):
    """Associate the existing ground DAMIT curves by mutual epoch matches."""
    records = []
    for series, (_, stations, band) in MPC_SERIES.items():
        available = mpc.loc[mpc.stn.isin(stations) & mpc.band.eq(band)]
        points = curves.loc[curves.series.eq(series)]
        offsets = (available.archive_jd.to_numpy()[None, :]
                   - points.reception_jd.to_numpy()[:, None]) * 86400
        within = np.abs(offsets) <= MATCH_SECONDS
        both = within & (within.sum(axis=1)[:, None] == 1) & (within.sum(axis=0) == 1)
        rows, matches = np.where(both)
        records.append(points.iloc[rows].assign(archive_id=available.iloc[matches].archive_id.to_numpy()))
    return pd.concat(records, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc", type=Path, default=FILES / "mpc_7065_ades_2026-12-11.json.gz")
    parser.add_argument("--source", type=Path, default=DATA / "dr4_7065_source.vot")
    parser.add_argument("--kernels", type=Path, default=DATA / "assist")
    parser.add_argument("--damit", type=Path, default=DATA / "A13081.lc.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/archive_photometry/rebuilt")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    planets = args.kernels / "linux_p1550p2650.440"
    asteroids = args.kernels / "sb441-n16.bsp"
    mpc = read_mpc(args.mpc)
    mpc = mpc.loc[np.isfinite(mpc.archive_mag)].copy().sort_values("archive_jd")
    assert mpc.archive_id.is_unique
    mpc["sigma_mag"] = mpc.sigma_mag.where(np.isfinite(mpc.sigma_mag) & mpc.sigma_mag.gt(0))
    pairs = match_damit(mpc, read_damit(args.damit))
    mpc["matched_damit"] = mpc.archive_id.isin(pairs.archive_id)
    emit, radius, delta, phase, sun, earth = geometry(mpc.archive_jd, args.source, planets, asteroids)
    mpc["emission_jd_tdb"] = emit
    mpc["r_au"] = radius
    mpc["delta_au"] = delta
    mpc["phase_deg"] = phase
    mpc["m_1au_mag"] = mpc.archive_mag - 5 * np.log10(radius * delta)
    for i, axis in enumerate("xyz"):
        mpc[f"sun_{axis}"] = sun[:, i]
        mpc[f"observer_{axis}"] = earth[:, i]
    fields = ["archive_id", "obstime", "archive_jd", "emission_jd_tdb", "stn", "band",
              "photcat", "mode", "archive_mag", "sigma_mag", "r_au", "delta_au", "phase_deg",
              "m_1au_mag", "matched_damit", "sun_x", "sun_y", "sun_z",
              "observer_x", "observer_y", "observer_z"]
    mpc[fields].rename(columns={"archive_mag": "m_apparent_mag", "archive_jd": "reception_jd_utc",
                                "stn": "station", "obstime": "reception_iso_utc"}).to_csv(
        args.output / "mpc_photometry.csv", index=False, float_format="%.10f")
    coverage = mpc.groupby(["stn", "band"], dropna=False).agg(
        n_mag=("archive_mag", "size"), n_sigma=("sigma_mag", "count"), n_matched=("matched_damit", "sum"),
        first_utc=("obstime", "min"), last_utc=("obstime", "max"))
    coverage.to_csv(args.output / "coverage.csv")
    # Validate this independently propagated geometry against the existing DAMIT vectors.
    compare = pairs.merge(
        mpc[["archive_id", "phase_deg", "r_au", "delta_au"]], on="archive_id", validate="many_to_one")
    phase_diff = compare.phase_deg - compare.solar_phase_deg
    distance_diff = 5 * np.log10(compare.r_au * compare.delta_au) - compare.distance_correction_mag
    checks = {"n_damit_matches": len(compare),
              "geometry_rms_phase_deg": float(np.sqrt(np.mean(phase_diff**2))),
              "geometry_rms_distance_correction_mag": float(np.sqrt(np.mean(distance_diff**2)))}
    inputs = (args.mpc, args.source, planets, asteroids, args.damit)
    hashes = {}
    for path in inputs:
        with path.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {"sha256": hashes,
                "dataset_sha256": hashlib.sha256((args.output / "mpc_photometry.csv").read_bytes()).hexdigest(),
                "n_native_magnitudes": len(mpc), "n_positive_sigma": int(mpc.sigma_mag.count()), **checks}
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata)


if __name__ == "__main__":
    main()
