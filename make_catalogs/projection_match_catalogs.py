"""
redMaPPer--DESI BGS projected catalog matching workflow.

This script rewrites the matching logic from ``projection_matchCatalogs.ipynb``
in a more explicit and safer way.  The main change is that the physical
aperture cut is applied directly to the candidate redMaPPer/BGS pairs, rather
than running a second all-to-all 3D search on already-expanded matched arrays.

The intended output is a broad parent galaxy-level table with one row per unique
redMaPPer-cluster/BGS-galaxy pair.  The table contains BGS columns,
redMaPPer cluster columns, optional redMaPPer member-galaxy columns, a central
flag, projected radius, geometric coverage fraction, and explicit weight
columns and all three spectroscopic-richness weighting stages. Scientific
cuts select candidates for the richness calculation only: no rows are
removed from the broad parent table. No later richness postprocessing is needed.

Weight convention:

    COMP_WEIGHT      = DESI/BGS completeness weight, 1 / PROB_OBS.
                       This combines target-observation completeness and
                       redshift/template success effects represented by
                       PROB_OBS in the DR2 catalog.
    GEOMETRIC_FRACTION = cluster-level geometric coverage fraction.
    GEOMETRIC_WEIGHT = 1 / GEOMETRIC_FRACTION, constant for a given cluster.
    LF_WEIGHT        = cluster-level luminosity-function completeness weight.
    TOTAL_WEIGHT     = COMP_WEIGHT * GEOMETRIC_WEIGHT * LF_WEIGHT.

The geometric coverage fraction is computed with MPI.  Rank 0 performs the
catalog matching, all ranks read disjoint subsets of random catalogs to count
random points around the cluster apertures, and rank 0 joins the final
geometric fraction onto the matched catalog.

Edit the configuration block below before running on NERSC.
"""

from __future__ import annotations

import pickle
import json
import sys
from pathlib import Path
import warnings
import time
from contextlib import contextmanager

import astropy.units as u
import astropy.cosmology.units as cu
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from astropy.table import Table, join, unique, vstack
from astropy.coordinates import SkyCoord
from scipy.integrate import quad
from scipy.spatial import KDTree

try:
    from mpi4py import MPI
except ImportError:
    MPI = None


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from make_catalogs.spectroscopic_richness import append_richness_to_matched

CATALOG_DIR = REPO_ROOT / "catalogs"
OUTPUT_DIR = CATALOG_DIR

RM_PICKLE = CATALOG_DIR / "redmapper_catalog_mem_combined.pkl"
BGS_LSSCAT_DIR = Path("/home/yunzhegu/data/desi/dr2/lss/v2")
BGS_CATALOG = BGS_LSSCAT_DIR / "BGS_BRIGHT_full.dat.fits"
RANDOM_DIR = BGS_LSSCAT_DIR

OUTPUT_PICKLE = OUTPUT_DIR / "bgs_clus_RM_gal_matched_with_weights.pickle"
OUTPUT_FITS = OUTPUT_DIR / "bgs_clus_RM_gal_matched_with_weights.fits"
OUTPUT_RICHNESS_AUDIT = OUTPUT_DIR / "bgs_clus_RM_gal_matched_with_weights_richness_audit.json"
LF_SUMMARY_CSV = CATALOG_DIR / "bgs_direct_lf_logL_global_vmax_schechter_fit_summary.csv"

PROJECTED_APERTURE_HMPC = 1.5
MIN_GEOMETRIC_FRACTION = 0.8
DZ_ABS_MAX = 0.2
RM_MEMBER_MATCH_MAX_SEP = 0.1 * u.arcsec
CENTRAL_RADIUS_HMPC = 0.005

RANDOM_DENSITY_PER_DEG2 = 2500.0
N_RANDOM_FILES = 4
RANDOM_PATTERN = "BGS_BRIGHT_{}_full.ran.fits"
RANDOM_GLOB_PATTERNS = [
    "BGS_BRIGHT_[0-3]_full.ran.fits",
]
BGS_DATA_GLOB_PATTERNS = [
    "BGS_BRIGHT_full.dat.fits",
]
N_KDTREE_WORKERS = 1
ADD_LF_WEIGHT_COLUMNS = True

R_MAG_LIMIT = 19.5
REFERENCE_LSTAR_FRACTION = 0.2  # BGS r-band proxy, not a converted RM i-band threshold.
LOG_L_MIN_FIT = 9.0
M_SUN_R_AB = 4.64

COSMO = Planck18
H = COSMO.H0.value / 100.0


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------

def spherical_to_cartesian(ra_deg, dec_deg):
    """Convert RA/Dec in degrees to unit-sphere Cartesian coordinates."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    return np.column_stack(
        (cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec))
    )


def comoving_distance_mpc(z):
    """Comoving transverse distance in Mpc for redshift array ``z``."""
    z = np.asarray(z, dtype=float)
    zq = z * cu.redshift
    return zq.to(u.Mpc, cu.redshift_distance(COSMO, kind="comoving")).value


def angular_radius_deg_from_hmpc(radius_hmpc, z):
    """
    Convert a projected comoving aperture in h^-1 Mpc to angular radius in deg.

    Astropy gives D_M in Mpc.  A comoving projected separation in h^-1 Mpc is

        R_hmpc = theta * D_M * h.

    Therefore theta = R_hmpc / (D_M * h).
    """
    dm_mpc = comoving_distance_mpc(z)
    theta_rad = np.asarray(radius_hmpc, dtype=float) / (dm_mpc * H)
    return np.rad2deg(theta_rad)


def projected_radius_hmpc(ra1, dec1, z_cluster, ra2, dec2):
    """Projected comoving separation at the cluster redshift, in h^-1 Mpc."""
    c1 = SkyCoord(ra=np.asarray(ra1) * u.deg, dec=np.asarray(dec1) * u.deg)
    c2 = SkyCoord(ra=np.asarray(ra2) * u.deg, dec=np.asarray(dec2) * u.deg)
    theta_rad = c1.separation(c2).rad
    return theta_rad * comoving_distance_mpc(z_cluster) * H


def rm_aperture_comoving_hmpc(clusters):
    """R_LAMBDA is physical h^-1 Mpc; use the adopted central spectrum for D_A.

    redmapper/cluster.py converts angular separations using cosmo.Da().
    Keep our existing comoving separation convention by multiplying by (1+z).
    Invalid radii fail explicitly rather than reverting to a fixed aperture.
    """
    key = 'FIXED_RADIUS_HMPC' if 'FIXED_RADIUS_HMPC' in clusters.colnames else 'R_LAMBDA'
    radius = np.ma.asarray(clusters[key], dtype=float).filled(np.nan)
    z = np.ma.asarray(clusters['Z_SPEC_central'], dtype=float).filled(np.nan)
    if np.any(~np.isfinite(radius) | (radius <= 0) | ~np.isfinite(z) | (z <= 0)):
        raise ValueError('RM aperture requires finite positive R_LAMBDA and central redshift')
    return radius * (1 + z)


def geometric_coverage_mask(table):
    """Retain >=80% estimated coverage; do not clip random fluctuations above one."""
    fraction = np.ma.asarray(table['GEOMETRIC_FRACTION'], dtype=float).filled(np.nan)
    return np.isfinite(fraction) & (fraction >= MIN_GEOMETRIC_FRACTION)


def mpi_context():
    """Return ``comm, rank, size`` with a serial fallback if mpi4py is absent."""
    if MPI is None:
        return None, 0, 1
    comm = MPI.COMM_WORLD
    return comm, comm.Get_rank(), comm.Get_size()


def mpi_print(rank, message):
    """Print a message with rank information."""
    print(f"[rank {rank}] {message}", flush=True)


# -----------------------------------------------------------------------------
# Catalog loading and preparation
# -----------------------------------------------------------------------------

def read_pickle_table(path: Path) -> Table:
    """Read a pickle object as an Astropy Table."""
    with path.open("rb") as handle:
        obj = pickle.load(handle)
    if isinstance(obj, Table):
        return obj
    if obj.__class__.__module__.startswith("pandas"):
        return Table.from_pandas(obj)
    if hasattr(obj, "to_pandas"):
        return Table.from_pandas(obj.to_pandas())
    return Table(obj)


def table_col(table: Table, preferred: str, *fallbacks: str) -> str:
    """Return the first available column name from preferred/fallback choices."""
    for col in (preferred, *fallbacks):
        if col in table.colnames:
            return col
    choices = ", ".join(repr(col) for col in (preferred, *fallbacks))
    raise KeyError(f"Missing required column. Tried: {choices}")


def load_redmapper_catalog(path: Path = RM_PICKLE):
    """Load all technically valid redMaPPer centers and split cluster/member tables."""
    rm_data = read_pickle_table(path)

    z_central_col = table_col(rm_data, "Z_SPEC_central", "Z_SPEC_x")
    z_member_col = table_col(rm_data, "Z_SPEC_member", "Z_SPEC_y")

    z_central = np.asarray(rm_data[z_central_col], dtype=float)
    good = (
        np.isfinite(z_central)
        & (z_central > 0.0)
    )
    rm_data = rm_data[good]

    cluster_cols = [
        "ID",
        "LAMBDA",
        "Z_LAMBDA",
        "R_LAMBDA",
        table_col(rm_data, "Z_SPEC_central", "Z_SPEC_x"),
        table_col(rm_data, "RA_central", "RA_x"),
        table_col(rm_data, "DEC_central", "DEC_x"),
        table_col(rm_data, "MODEL_MAG_R_central", "MODEL_MAG_R_x"),
        table_col(rm_data, "MODEL_MAGERR_R_central", "MODEL_MAGERR_R_x"),
    ]
    member_cols = [
        "ID",
        table_col(rm_data, "Z_SPEC_member", "Z_SPEC_y"),
        table_col(rm_data, "RA_member", "RA_y"),
        table_col(rm_data, "DEC_member", "DEC_y"),
        table_col(rm_data, "R_member", "R"),
        table_col(rm_data, "P_member", "P"),
        table_col(rm_data, "MODEL_MAG_R_member", "MODEL_MAG_R_y"),
        table_col(rm_data, "MODEL_MAGERR_R_member", "MODEL_MAGERR_R_y"),
    ]
    if 'IS_CENTRAL_MEMBER' in rm_data.colnames:
        member_cols.append('IS_CENTRAL_MEMBER')
    for key in ('CENTER_SOURCE', 'CENTER_SEARCH_Z', 'CENTER_SEARCH_SOURCE',
                'RM_SELECTION_Z', 'RM_SELECTION_SOURCE', 'Z_BGS_CENTER',
                'RA_BGS_CENTER', 'DEC_BGS_CENTER', 'center_sep_arcsec', 'BGS_CENTER_DZ'):
        if key in rm_data.colnames:
            cluster_cols.append(key)
    cluster_cols = list(dict.fromkeys(cluster_cols))
    member_cols = list(dict.fromkeys(member_cols))

    rm_clus = unique(rm_data[cluster_cols], keys="ID")
    rm_gal = rm_data[member_cols]

    rename_map = {
        "Z_SPEC_x": "Z_SPEC_central",
        "RA_x": "RA_central",
        "DEC_x": "DEC_central",
        "MODEL_MAG_R_x": "MODEL_MAG_R_central",
        "MODEL_MAGERR_R_x": "MODEL_MAGERR_R_central",
        "Z_SPEC_y": "Z_SPEC_member",
        "RA_y": "RA_member",
        "DEC_y": "DEC_member",
        "R": "R_member",
        "P": "P_member",
        "MODEL_MAG_R_y": "MODEL_MAG_R_member",
        "MODEL_MAGERR_R_y": "MODEL_MAGERR_R_member",
    }
    for table in (rm_clus, rm_gal):
        for old, new in rename_map.items():
            if old in table.colnames and new not in table.colnames:
                table.rename_column(old, new)
    return rm_clus, rm_gal


def select_bgs_centers(rm_clusters, bgs):
    """Search around original RM positions, using photo-z only for distance.

    Returns one nearest eligible BGS spectrum per cluster, plus search provenance.
    Does not designate the identity-based RM central or promote photo-z to spec-z.
    """
    z = np.ma.asarray(rm_clusters['Z_SPEC'], dtype=float).filled(np.nan)
    photo = np.ma.asarray(rm_clusters['Z_LAMBDA'], dtype=float).filled(np.nan)
    spec_ok = np.isfinite(z) & (z > 0) & (z < 1)
    search_z = np.where(spec_ok, z, photo)
    ra = np.ma.asarray(rm_clusters['RA'], dtype=float).filled(np.nan)
    dec = np.ma.asarray(rm_clusters['DEC'], dtype=float).filled(np.nan)
    valid = np.isfinite(search_z) & (search_z > 0) & (search_z < 1)
    valid &= np.isfinite(ra) & np.isfinite(dec) & (abs(dec) <= 90)
    out = Table({'ID': rm_clusters['ID'], 'CENTER_SEARCH_Z': search_z,
                 'CENTER_SEARCH_SOURCE': np.where(spec_ok, 'SDSS_SPEC', 'RM_PHOTO')})
    out['CENTER_SEARCH_SOURCE'][~valid] = 'INVALID'
    for name in ('RA_BGS_CENTER', 'DEC_BGS_CENTER', 'Z_BGS_CENTER', 'center_sep_arcsec'):
        out[name] = np.full(len(out), np.nan)
    bz = np.ma.asarray(bgs['Z_BGS'], dtype=float).filled(np.nan)
    br = np.ma.asarray(bgs['RA_BGS'], dtype=float).filled(np.nan)
    bd = np.ma.asarray(bgs['DEC_BGS'], dtype=float).filled(np.nan)
    good = np.isfinite(bz) & (bz > 0) & (bz < 1)
    good &= np.isfinite(br) & np.isfinite(bd) & (abs(bd) <= 90)
    if not np.any(valid) or not np.any(good):
        return out
    ci, bi = np.flatnonzero(valid), np.flatnonzero(good)
    centers = SkyCoord(ra[valid]*u.deg, dec[valid]*u.deg)
    galaxies = SkyCoord(br[good]*u.deg, bd[good]*u.deg)
    nearest, sep, _ = centers.match_to_catalog_sky(galaxies)
    radius = angular_radius_deg_from_hmpc(CENTRAL_RADIUS_HMPC, search_z[valid])
    inside = sep.deg < radius
    rows, sources = ci[inside], bi[nearest[inside]]
    for dest, values in [('RA_BGS_CENTER', br), ('DEC_BGS_CENTER', bd), ('Z_BGS_CENTER', bz)]:
        out[dest][rows] = values[sources]
    out['center_sep_arcsec'][rows] = sep.arcsec[inside]
    return out


def discover_files(path: Path, patterns: list[str]) -> list[Path]:
    """Return FITS files from a file path or directory using candidate patterns."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(path.glob(pattern)))

    # Preserve order while removing duplicates introduced by overlapping globs.
    seen = set()
    unique_files = []
    for file_path in files:
        resolved = str(file_path)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_files.append(file_path)
    return unique_files


def standardize_column_name(table: Table, canonical: str, candidates: list[str], required: bool = True):
    """Rename the first available candidate column to a canonical name."""
    if canonical in table.colnames:
        return canonical

    for candidate in candidates:
        if candidate in table.colnames:
            table.rename_column(candidate, canonical)
            return canonical

    if required:
        preview = ", ".join(table.colnames[:80])
        raise KeyError(
            f"Could not find required column {canonical!r}. "
            f"Tried candidates: {candidates}. Available columns begin with: {preview}"
        )
    return None


def load_bgs_catalog(path: Path = BGS_CATALOG):
    """Load DESI BGS catalog(s) and standardize key column names."""
    paths = discover_files(path, BGS_DATA_GLOB_PATTERNS)
    if len(paths) == 0:
        raise FileNotFoundError(
            f"No BGS clustering data files found in {path}. "
            f"Tried patterns: {BGS_DATA_GLOB_PATTERNS}"
        )

    if len(paths) != 1:
        raise ValueError(f"Expected one DR2 BGS Bright full data file, found {len(paths)}: {paths}")

    print(f"Reading BGS catalog: {paths[0]}")
    bgs = Table.read(paths[0])

    standardize_column_name(bgs, "RA_BGS", ["RA", "TARGET_RA"])
    standardize_column_name(bgs, "DEC_BGS", ["DEC", "TARGET_DEC"])
    standardize_column_name(
        bgs,
        "Z_BGS",
        ["Z", "Z_not4clus", "Z_NOT4CLUS", "Z_COSMO", "Z_RR", "Z_DESI"],
    )
    standardize_column_name(bgs, "TARGETID", ["TARGETID", "TARGET_ID"])

    if "PROB_OBS" not in bgs.colnames:
        raise KeyError("DR2 BGS catalog must contain PROB_OBS.")
    prob_obs = np.ma.asarray(bgs["PROB_OBS"], dtype=float).filled(np.nan)
    valid_prob = np.isfinite(prob_obs) & (prob_obs > 0) & (prob_obs <= 1)
    print(
        f"BGS probability selection: retaining {valid_prob.sum():,}/{len(bgs):,} rows; "
        f"excluding {(~valid_prob).sum():,} rows with invalid PROB_OBS "
        "(require finite 0 < PROB_OBS <= 1)"
    )
    if not np.any(valid_prob):
        raise ValueError("No BGS rows have valid PROB_OBS; cannot perform matching.")
    # Exclude ineligible galaxies before pairing, not entire clusters.
    bgs = bgs[valid_prob]
    with np.errstate(over="ignore"):
        comp_weight = 1.0 / prob_obs[valid_prob]
    if not np.all(np.isfinite(comp_weight)):
        raise ValueError("Valid PROB_OBS produced nonfinite inverse weights; inspect tiny probabilities.")
    bgs["COMP_WEIGHT"] = comp_weight

    required_keep_cols = [
        "TARGETID",
        "RA_BGS",
        "DEC_BGS",
        "Z_BGS",
        "PROB_OBS",
        "COMP_WEIGHT",
    ]
    optional_keep_cols = [
        "FLUX_G",
        "FLUX_R",
        "FLUX_Z",
        "FLUX_W1",
        "FLUX_W2",
        "flux_g_dered",
        "flux_r_dered",
        "flux_z_dered",
        "flux_w1_dered",
        "flux_w2_dered",
    ]
    keep_cols = required_keep_cols + [col for col in optional_keep_cols if col in bgs.colnames]
    return bgs[keep_cols]


def add_weight_columns(table: Table) -> Table:
    """
    Add explicit completeness, geometric, LF, and total weight columns.

    ``GEOMETRIC_FRACTION`` and ``LF_WEIGHT`` are cluster-level quantities.  This
    function assumes they have already been joined onto each galaxy row by
    ``ID``.  If no LF correction has been computed yet, ``LF_WEIGHT`` defaults
    to 1.
    """
    out = table.copy()

    if "COMP_WEIGHT" not in out.colnames:
        if "PROB_OBS" in out.colnames:
            prob_obs = np.asarray(out["PROB_OBS"], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out["COMP_WEIGHT"] = 1.0 / prob_obs
        elif "IID_WEIGHT" in out.colnames:
            out["COMP_WEIGHT"] = np.asarray(out["IID_WEIGHT"], dtype=float)
        elif "WEIGHT" in out.colnames:
            out["COMP_WEIGHT"] = np.asarray(out["WEIGHT"], dtype=float)
        else:
            out["COMP_WEIGHT"] = np.ones(len(out), dtype=float)

    if "GEOMETRIC_FRACTION" not in out.colnames:
        if "geoFrac" in out.colnames:
            out["GEOMETRIC_FRACTION"] = np.asarray(out["geoFrac"], dtype=float)
        else:
            out["GEOMETRIC_FRACTION"] = np.ones(len(out), dtype=float)

    if "LF_WEIGHT" not in out.colnames:
        if "lf_weight" in out.colnames:
            out["LF_WEIGHT"] = np.asarray(out["lf_weight"], dtype=float)
        else:
            out["LF_WEIGHT"] = np.ones(len(out), dtype=float)

    comp = np.asarray(out["COMP_WEIGHT"], dtype=float)
    geo = np.asarray(out["GEOMETRIC_FRACTION"], dtype=float)
    lf = np.asarray(out["LF_WEIGHT"], dtype=float)
    comp[~np.isfinite(comp) | (comp <= 0)] = 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        geometric_weight = 1.0 / geo
        total_weight = comp * geometric_weight * lf

    geometric_weight[~np.isfinite(geometric_weight)] = 0.0
    total_weight[~np.isfinite(total_weight)] = 0.0

    out["GEOMETRIC_WEIGHT"] = geometric_weight
    out["TOTAL_WEIGHT"] = total_weight
    return out


def read_lf_fit_summary(path: Path) -> dict[str, float]:
    """Read the first row of the global LF fit summary CSV."""
    summary = pd.read_csv(path)
    if len(summary) == 0:
        raise ValueError(f"LF summary has no rows: {path}")
    required = ["log10_L_star", "alpha"]
    missing = [col for col in required if col not in summary.columns]
    if missing:
        raise KeyError(f"LF summary missing required columns: {missing}")

    row = summary.iloc[0]
    return {
        "log10_L_star": float(row["log10_L_star"]),
        "alpha": float(row["alpha"]),
        "M_star_minus_5logh": float(row["M_star_minus_5logh"])
        if "M_star_minus_5logh" in summary.columns
        else np.nan,
    }


def distance_modulus(z):
    """Distance modulus for redshift array z."""
    z = np.asarray(z, dtype=float)
    dist = (z * cu.redshift).to(u.pc, cu.redshift_distance(COSMO, kind="luminosity"))
    return 5.0 * np.log10(dist.value / 10.0)


def M_minus_5logh_from_apparent(mag, z):
    """Return M - 5 log10(h), matching the LF notebook convention."""
    return np.asarray(mag, dtype=float) - distance_modulus(z) - 5.0 * np.log10(H)


def logL_from_M_minus_5logh(M_h):
    """Log-luminosity variable used by the LF notebook."""
    return -0.4 * (np.asarray(M_h, dtype=float) - M_SUN_R_AB)


def magnitude_limit_to_logL(z, m_lim=R_MAG_LIMIT):
    """Log-luminosity implied by the apparent magnitude limit at redshift z."""
    M_lim_h = M_minus_5logh_from_apparent(m_lim, z)
    return logL_from_M_minus_5logh(M_lim_h)


def schechter_logL_shape(logL_values, logL_star, alpha):
    """Single-Schechter shape per dex, without normalization."""
    x = 10.0 ** (np.asarray(logL_values, dtype=float) - logL_star)
    return np.log(10.0) * x ** (alpha + 1.0) * np.exp(-x)


def integrate_schechter_logL_from(logL_min, logL_star, alpha, logL_max=14.0):
    """Integrate the Schechter shape from logL_min to logL_max."""
    value, _ = quad(
        lambda ell: schechter_logL_shape(ell, logL_star, alpha),
        float(logL_min),
        float(logL_max),
        epsabs=1e-10,
        epsrel=1e-6,
        limit=200,
    )
    return value


def lf_observed_fraction_logL(logL_lim, logL_ref, logL_star, alpha):
    """
    Fraction of the reference LF observable above a redshift-dependent limit.

    This abundance ratio may exceed one when the survey is deeper than the
    reference threshold; its inverse then downweights the observed counts.
    """
    logL_lim = np.asarray(logL_lim, dtype=float)
    frac = np.full(len(logL_lim), np.nan, dtype=float)
    denom = integrate_schechter_logL_from(logL_ref, logL_star, alpha)
    if denom <= 0 or not np.isfinite(denom):
        return frac

    logL_lim_eff = logL_lim
    for i, ell in enumerate(logL_lim_eff):
        if not np.isfinite(ell):
            continue
        frac[i] = integrate_schechter_logL_from(ell, logL_star, alpha) / denom

    return frac


def add_lf_weight_columns(table: Table, lf_summary_csv: Path = LF_SUMMARY_CSV) -> Table:
    """
    Add one luminosity-function completeness weight per cluster ID.

    The LF factor is cluster-level: all galaxies in the same redMaPPer cluster
    receive the same ``LF_WEIGHT``.  After joining the LF table, this recomputes
    ``GEOMETRIC_WEIGHT`` and ``TOTAL_WEIGHT`` so the final total weight includes
    completeness, geometry, and LF corrections.
    """
    if not ADD_LF_WEIGHT_COLUMNS:
        return add_weight_columns(table)

    if not lf_summary_csv.exists():
        raise FileNotFoundError(
            f"LF summary file does not exist: {lf_summary_csv}. "
            "Run the LF fit notebook/script first, or set ADD_LF_WEIGHT_COLUMNS=False."
        )

    out = table.copy()
    if "ID" not in out.colnames:
        raise KeyError("Input catalog must contain an 'ID' column.")
    z_central_col = table_col(out, "Z_SPEC_central", "Z_SPEC_x")

    lf_params = read_lf_fit_summary(lf_summary_csv)
    cluster_table = unique(out[["ID", z_central_col]], keys="ID")
    z_cluster = np.asarray(cluster_table[z_central_col], dtype=float)

    logL_lim = magnitude_limit_to_logL(z_cluster, R_MAG_LIMIT)
    logL_ref = lf_params["log10_L_star"] + np.log10(REFERENCE_LSTAR_FRACTION)

    obs_frac = lf_observed_fraction_logL(
        logL_lim,
        logL_ref,
        lf_params["log10_L_star"],
        lf_params["alpha"],
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        lf_weight = 1.0 / obs_frac
    lf_weight[~np.isfinite(lf_weight)] = np.nan

    lf_table = Table()
    lf_table["ID"] = np.asarray(cluster_table["ID"])
    lf_table["lf_z_cluster"] = z_cluster
    lf_table["logL_lim_lf"] = logL_lim
    lf_table["logL_ref_lf"] = np.full(len(lf_table), logL_ref)
    lf_table["lf_log10_L_star"] = np.full(len(lf_table), lf_params["log10_L_star"])
    lf_table["lf_M_star_minus_5logh"] = np.full(len(lf_table), lf_params["M_star_minus_5logh"])
    lf_table["lf_alpha"] = np.full(len(lf_table), lf_params["alpha"])
    lf_table["lf_observed_fraction"] = obs_frac
    lf_table["LF_WEIGHT"] = lf_weight

    for col in lf_table.colnames:
        if col != "ID" and col in out.colnames:
            out.remove_column(col)

    out = join(out, lf_table, keys="ID", join_type="left", metadata_conflicts="silent")
    return add_weight_columns(out)


# -----------------------------------------------------------------------------
# Matching steps
# -----------------------------------------------------------------------------

def match_bgs_to_clusters_projected(
    rm_clus: Table,
    bgs: Table,
    aperture_hmpc: float | None = None,
    dz_abs_max: float = DZ_ABS_MAX,
    bgs_coord=None,
) -> Table:
    """
    Match BGS galaxies to redMaPPer cluster centers in projected radius.

    Steps:
    1. Use one broad angular search radius large enough for the lowest-redshift
       cluster in the sample.
    2. For each candidate pair, compute the projected separation at the cluster
       redshift.
    3. Keep pairs inside each cluster's physical R_LAMBDA. An explicit
       aperture_hmpc overrides this with a fixed comoving radius for tests.
    4. Apply a broad redshift-difference sanity cut.
    """
    if not len(rm_clus) or not len(bgs):
        return Table()
    rm_coord = SkyCoord(ra=rm_clus["RA_central"] * u.deg, dec=rm_clus["DEC_central"] * u.deg)
    if bgs_coord is None:
        bgs_coord = SkyCoord(ra=bgs["RA_BGS"] * u.deg, dec=bgs["DEC_BGS"] * u.deg)

    radii = (rm_aperture_comoving_hmpc(rm_clus) if aperture_hmpc is None
             else np.full(len(rm_clus), aperture_hmpc, dtype=float))
    if np.any(~np.isfinite(radii) | (radii <= 0)):
        raise ValueError('Aperture radii must be finite and positive')
    rm_clus = rm_clus.copy()
    rm_clus['RM_APERTURE_HMPC'] = radii / (1 + np.asarray(rm_clus['Z_SPEC_central']))
    rm_clus['APERTURE_COMOVING_HMPC'] = radii
    theta_deg = angular_radius_deg_from_hmpc(radii, rm_clus["Z_SPEC_central"])
    rm_clus['RM_APERTURE_DEG'] = theta_deg
    max_theta = np.nanmax(theta_deg) * u.deg
    print(f"Angular preselection radius: {max_theta.to(u.arcmin):.3f}")

    idx_rm, idx_bgs, d2d, _ = bgs_coord.search_around_sky(rm_coord, max_theta)
    if len(idx_rm) == 0:
        warnings.warn("No redMaPPer/BGS angular candidate pairs found.", RuntimeWarning)
        return Table()

    rm_pair = rm_clus[idx_rm]
    bgs_pair = bgs[idx_bgs]

    rproj_hmpc = projected_radius_hmpc(
        rm_pair["RA_central"],
        rm_pair["DEC_central"],
        rm_pair["Z_SPEC_central"],
        bgs_pair["RA_BGS"],
        bgs_pair["DEC_BGS"],
    )
    keep_radius = np.isfinite(rproj_hmpc) & (rproj_hmpc < radii[idx_rm])

    rm_pair = rm_pair[keep_radius]
    bgs_pair = bgs_pair[keep_radius]
    rproj_hmpc = rproj_hmpc[keep_radius]

    dz = (bgs_pair["Z_BGS"] - rm_pair["Z_SPEC_central"]) / (1.0 + rm_pair["Z_SPEC_central"])
    keep_dz = np.isfinite(dz) & (np.abs(dz) <= dz_abs_max)

    rm_pair = rm_pair[keep_dz]
    bgs_pair = bgs_pair[keep_dz]
    rproj_hmpc = rproj_hmpc[keep_dz]
    dz = dz[keep_dz]

    matched = bgs_pair.copy()
    for col in rm_pair.colnames:
        matched[col] = rm_pair[col]
    matched["R_PROJ_HMPC"] = rproj_hmpc
    matched["DZ_CLUSTER"] = dz
    matched["central_flag"] = rproj_hmpc < CENTRAL_RADIUS_HMPC

    matched = unique(matched, keys=["ID", "TARGETID"])
    return matched


@contextmanager
def shared_bgs_catalog(comm, path):
    """One filtered BGS read on rank zero; numeric columns shared on one node.

    Only the required/optional columns retained by load_bgs_catalog are shared.
    Coordinate objects and KD trees remain private per rank. Views must not
    outlive this context. A second node is rejected rather than duplicated.
    """
    node = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
    if not comm.allreduce(node.size == comm.size, op=MPI.LAND):
        node.Free()
        raise ValueError('Shared BGS matching requires all MPI ranks on one node')
    windows = []
    shared = Table()
    try:
        original = load_bgs_catalog(path) if comm.rank == 0 else None
        if comm.rank == 0:
            for col in original.itercols():
                if col.dtype.kind not in 'biuf' or col.ndim != 1:
                    raise TypeError(f'Unsupported shared column {col.name}: {col.dtype}')
                if np.any(np.ma.getmaskarray(col)):
                    raise ValueError(f'Masked shared column {col.name}; resolve missing values first')
            metadata = [(name, len(original), original[name].dtype.newbyteorder('=').str)
                        for name in original.colnames]
        else:
            metadata = None
        metadata = comm.bcast(metadata, root=0)
        if comm.rank == 0:
            shared_bytes = sum(length*np.dtype(dtype).itemsize for _, length, dtype in metadata)
            print(f'Sharing {shared_bytes / 1024**3:.3f} GiB of BGS columns across '
                  f'{comm.size} ranks (private coordinate trees are additional)', flush=True)
        for name, length, dtype_str in metadata:
            dtype = np.dtype(dtype_str)
            win = MPI.Win.Allocate_shared(length*dtype.itemsize if comm.rank == 0 else 0,
                                          dtype.itemsize, comm=node)
            windows.append(win)
            buffer, _ = win.Shared_query(0)
            array = np.ndarray((length,), dtype=dtype, buffer=buffer)
            win.Lock_all()
            if comm.rank == 0:
                array[:] = original[name]
            win.Sync()
            node.Barrier()
            win.Sync()
            win.Unlock_all()
            array.flags.writeable = False
            shared.add_column(array, name=name, copy=False)
            if not np.shares_memory(np.asarray(shared[name]), array):
                raise RuntimeError(f'Unexpected copy of shared BGS column {name}')
        del original
        yield shared
    except Exception:
        # A rank-local failure must not strand peers in a collective/free.
        if comm.size > 1:
            comm.Abort(1)
        raise
    finally:
        del shared
        node.Barrier()
        for win in reversed(windows):
            win.Free()
        node.Free()


def cluster_partition_indices(nclusters, rank, size):
    """Disjoint round-robin ownership with counts differing by at most one."""
    return np.arange(rank, nclusters, size, dtype=int)


def match_clusters_shared(rm_clus, rm_gal, comm, bgs_path, shard_dir, batch_size=100):
    """Parallel matching with per-batch disk shards, then a rank-zero merge.

    Shards are diagnostic intermediates, not an automatic resume protocol.
    A fresh directory is required to prevent mixing runs.
    """
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    start = time.monotonic()
    rank, size = comm.rank, comm.size
    shard_dir = Path(shard_dir)
    if rank == 0:
        shard_dir.mkdir(parents=True, exist_ok=False)
        if len(np.unique(rm_clus['ID'])) != len(rm_clus):
            raise ValueError('Cluster IDs must be unique before partitioning')
        subsets = [rm_clus[cluster_partition_indices(len(rm_clus), r, size)] for r in range(size)]
        member_subsets = [rm_gal[np.isin(rm_gal['ID'], subset['ID'])] for subset in subsets]
    else:
        subsets = member_subsets = None
    local_clusters = comm.scatter(subsets, root=0)
    local_members = comm.scatter(member_subsets, root=0)
    del subsets, member_subsets
    files, npairs = [], 0
    mpi_print(rank, f'assigned {len(local_clusters)} clusters for matching')
    with shared_bgs_catalog(comm, bgs_path) as bgs:
        coords = (SkyCoord(ra=bgs['RA_BGS']*u.deg, dec=bgs['DEC_BGS']*u.deg)
                  if len(local_clusters) else None)
        for offset in range(0, len(local_clusters), batch_size):
            subset = local_clusters[offset:offset+batch_size]
            matches = match_bgs_to_clusters_projected(subset, bgs, bgs_coord=coords)
            if len(matches):
                members = local_members[np.isin(local_members['ID'], subset['ID'])]
                matches = attach_redmapper_member_match(matches, members)
                path = shard_dir / f'rank_{rank:04d}_batch_{offset//batch_size:05d}.pickle'
                temporary = path.with_suffix('.tmp')
                with temporary.open('xb') as handle:
                    pickle.dump(matches, handle, protocol=pickle.HIGHEST_PROTOCOL)
                temporary.replace(path)
                files.append(str(path))
                npairs += len(matches)
            mpi_print(rank, f'matching processed {min(offset+batch_size, len(local_clusters))}/'
                      f'{len(local_clusters)} clusters, {npairs} pairs so far')
        del coords
    records = comm.gather(dict(rank=rank, assigned_clusters=len(local_clusters),
                               cluster_ids=np.asarray(local_clusters['ID']).astype(str).tolist(),
                               pairs=npairs, seconds=time.monotonic()-start, files=files), root=0)
    if rank != 0:
        return None
    assigned = [key for record in records for key in record['cluster_ids']]
    if sorted(assigned) != sorted(np.asarray(rm_clus['ID']).astype(str).tolist()):
        raise ValueError('Parallel cluster ownership is incomplete or duplicated')
    parts = [read_pickle_table(Path(path)) for record in records for path in record['files']]
    if not parts:
        raise ValueError('No matched pairs across any MPI rank')
    result = vstack(parts, join_type='exact', metadata_conflicts='silent')
    result.sort(['ID', 'TARGETID'])
    if len(unique(result, keys=['ID', 'TARGETID'])) != len(result):
        raise ValueError('Duplicate cluster/galaxy pairs across matching shards')
    (shard_dir / 'matching_summary.json').write_text(json.dumps(records, indent=2)+'\n')
    return result


def attach_redmapper_member_match(
    bgs_matched: Table,
    rm_gal: Table,
    max_sep=RM_MEMBER_MATCH_MAX_SEP,
) -> Table:
    """
    Mark BGS rows that are also redMaPPer member-galaxy rows.

    A match is required to be within ``max_sep`` on the sky and to have the same
    redMaPPer cluster ID.  If multiple candidate member rows match the same BGS
    row, the closest one is used.
    """
    out = bgs_matched.copy()
    out["RM_gal_flag"] = False

    member_cols = [col for col in rm_gal.colnames if col != "ID"]
    for col in member_cols:
        out[col] = np.full(len(out), -1.0)
    if 'IS_CENTRAL_MEMBER' in rm_gal.colnames:
        out['IS_CENTRAL'] = np.zeros(len(out), dtype=bool)

    if len(out) == 0 or len(rm_gal) == 0:
        return out

    rm_coord = SkyCoord(ra=rm_gal["RA_member"] * u.deg, dec=rm_gal["DEC_member"] * u.deg)
    bgs_coord = SkyCoord(ra=out["RA_BGS"] * u.deg, dec=out["DEC_BGS"] * u.deg)
    idx_rm, idx_bgs, d2d, _ = bgs_coord.search_around_sky(rm_coord, max_sep)

    if len(idx_rm) == 0:
        return out

    same_cluster = np.asarray(rm_gal["ID"][idx_rm]) == np.asarray(out["ID"][idx_bgs])
    idx_rm = idx_rm[same_cluster]
    idx_bgs = idx_bgs[same_cluster]
    d2d = d2d[same_cluster]

    order = np.argsort(d2d)
    filled = set()
    for i in order:
        bgs_i = int(idx_bgs[i])
        if bgs_i in filled:
            continue
        rm_i = int(idx_rm[i])
        out["RM_gal_flag"][bgs_i] = True
        for col in member_cols:
            out[col][bgs_i] = rm_gal[col][rm_i]
        if 'IS_CENTRAL_MEMBER' in rm_gal.colnames:
            out['IS_CENTRAL'][bgs_i] = bool(rm_gal['IS_CENTRAL_MEMBER'][rm_i])
        filled.add(bgs_i)

    return out


# -----------------------------------------------------------------------------
# Parallel geometric fraction
# -----------------------------------------------------------------------------

def discover_random_files(path: Path = RANDOM_DIR) -> list[Path]:
    """Discover random catalogs for geometric-fraction calculations."""
    random_files = discover_files(path, RANDOM_GLOB_PATTERNS)
    if len(random_files) == 0:
        legacy_files = [
            Path(path) / RANDOM_PATTERN.format(random_index)
            for random_index in range(N_RANDOM_FILES)
            if (Path(path) / RANDOM_PATTERN.format(random_index)).exists()
        ]
        random_files = legacy_files
    if len(random_files) == 0:
        raise FileNotFoundError(
            f"No random catalogs found in {path}. "
            f"Tried patterns: {RANDOM_GLOB_PATTERNS} and {RANDOM_PATTERN}"
        )
    return random_files


def assigned_random_files(random_files: list[Path], rank: int, size: int):
    """Return the random catalog paths assigned to this MPI rank."""
    return random_files[rank::size]


def count_randoms_for_rank(cluster_xyz, aperture_chord_radius, random_files, rank: int, size: int):
    """Count random points around every cluster for the files assigned to rank."""
    local_counts = np.zeros(len(cluster_xyz), dtype=np.float64)
    local_files_read = 0

    for random_path in assigned_random_files(random_files, rank, size):
        if not random_path.exists():
            mpi_print(rank, f"missing random catalog: {random_path}")
            continue

        mpi_print(rank, f"reading random catalog {random_path.name}")
        ran = Table.read(random_path)
        random_xyz = spherical_to_cartesian(ran["RA"], ran["DEC"])
        tree = KDTree(random_xyz)
        counts = tree.query_ball_point(
            cluster_xyz,
            aperture_chord_radius,
            workers=N_KDTREE_WORKERS,
            return_length=True,
        )
        local_counts += np.asarray(counts, dtype=np.float64)
        local_files_read += 1
        mpi_print(rank, f"counted {len(ran):,} random points in {random_path.name}")

        del ran, random_xyz, tree, counts

    return local_counts, local_files_read


def build_geo_table(rm_clus: Table, total_counts, n_files_read: int) -> Table:
    """Build a cluster-level geometric-fraction table."""
    if n_files_read <= 0:
        raise ValueError('Geometric coverage requires at least one random catalog')
    radii = rm_aperture_comoving_hmpc(rm_clus)
    theta_deg = angular_radius_deg_from_hmpc(radii, rm_clus["Z_SPEC_central"])
    area_deg2 = np.pi * theta_deg**2
    expected_per_file = area_deg2 * RANDOM_DENSITY_PER_DEG2
    expected_total = expected_per_file * n_files_read

    with np.errstate(divide="ignore", invalid="ignore"):
        geo_frac = np.asarray(total_counts, dtype=float) / expected_total
    geo_frac[~np.isfinite(geo_frac)] = np.nan

    out = Table()
    out["ID"] = rm_clus["ID"]
    out["RA_central"] = rm_clus["RA_central"]
    out["DEC_central"] = rm_clus["DEC_central"]
    out["Z_SPEC_central"] = rm_clus["Z_SPEC_central"]
    out['RM_APERTURE_HMPC'] = radii / (1 + np.asarray(rm_clus['Z_SPEC_central']))
    out['APERTURE_COMOVING_HMPC'] = radii
    out['RM_APERTURE_DEG'] = theta_deg
    out["angRad_deg"] = theta_deg
    out["sq_deg"] = area_deg2
    out['N_RANDOM_EXPECTED_PER_FILE'] = expected_per_file
    out["N_random_total"] = total_counts
    out["N_random_files_GEOMETRIC_FRACTION"] = n_files_read
    out["GEOMETRIC_FRACTION"] = geo_frac
    return out


def compute_geo_fraction_parallel(rm_clus: Table, comm, rank: int, size: int):
    """
    Compute geometric fraction with MPI.

    The random catalogs are split by file index across ranks.  Each rank counts
    randoms around every cluster for its assigned files, then rank 0 sums the
    counts and converts them into a footprint fraction.
    """
    if rank == 0:
        theta_deg = angular_radius_deg_from_hmpc(rm_aperture_comoving_hmpc(rm_clus), rm_clus["Z_SPEC_central"])
        theta_rad = np.deg2rad(theta_deg)
        aperture_chord_radius = 2.0 * np.sin(0.5 * theta_rad)
        cluster_xyz = spherical_to_cartesian(rm_clus["RA_central"], rm_clus["DEC_central"])
        random_files = discover_random_files(RANDOM_DIR)
        print(f"Discovered random catalogs: {len(random_files):,}")
    else:
        aperture_chord_radius = None
        cluster_xyz = None
        random_files = None

    if comm is not None:
        cluster_xyz = comm.bcast(cluster_xyz, root=0)
        aperture_chord_radius = comm.bcast(aperture_chord_radius, root=0)
        random_files = comm.bcast(random_files, root=0)

    local_counts, local_files_read = count_randoms_for_rank(
        cluster_xyz,
        aperture_chord_radius,
        random_files,
        rank,
        size,
    )

    if comm is None:
        total_counts = local_counts
        total_files_read = local_files_read
    else:
        total_counts = np.zeros_like(local_counts)
        comm.Reduce(local_counts, total_counts, op=MPI.SUM, root=0)
        total_files_read = comm.reduce(local_files_read, op=MPI.SUM, root=0)

    if rank != 0:
        return None

    if total_files_read == 0:
        raise RuntimeError(f"No random catalogs were read from {RANDOM_DIR}")

    return build_geo_table(rm_clus, total_counts, total_files_read)


def main(argv=()) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts-only', action='store_true',
                        help='Save weighted counts without fitting/subtracting a continuum')
    parser.add_argument('--output-prefix', type=Path,
                        help='New output prefix; existing files are never overwritten')
    parser.add_argument('--rm-input', type=Path, default=RM_PICKLE)
    parser.add_argument('--parallel-matching', action='store_true',
                        help='Share BGS on one node and split clusters across MPI ranks')
    parser.add_argument('--match-batch-size', type=int, default=100,
                        help='Clusters per matching batch within each rank')
    parser.add_argument('--max-clusters', type=int, default=0,
                        help='Limit cluster count for a smoke test; 0 means all')
    parser.add_argument('--fixed-radius-hmpc', type=float, help='Override R_LAMBDA with a fixed physical radius in h^-1 Mpc')
    args = parser.parse_args(argv)
    if args.fixed_radius_hmpc is not None and not (np.isfinite(args.fixed_radius_hmpc) and args.fixed_radius_hmpc > 0):
        parser.error('fixed radius must be finite and positive')
    aperture = ('physical R_LAMBDA' if args.fixed_radius_hmpc is None else
                f'fixed physical {args.fixed_radius_hmpc:g} h^-1 Mpc')
    if args.max_clusters < 0 or args.match_batch_size < 1:
        parser.error('Require max-clusters >= 0 and match-batch-size >= 1')
    prefix = args.output_prefix or OUTPUT_DIR / (
        'bgs_clus_RM_gal_matched_precontinuum' if args.counts_only
        else 'bgs_clus_RM_gal_matched_with_weights')
    paths = [Path(str(prefix) + suffix) for suffix in ('.pickle', '.fits', '_richness_audit.json')]
    if args.output_prefix is None and not args.counts_only:
        paths = [OUTPUT_PICKLE, OUTPUT_FITS, OUTPUT_RICHNESS_AUDIT]
    coverage_path = Path(str(prefix) + '_cluster_coverage.fits')
    if any(p.exists() for p in [*paths, coverage_path]):
        raise FileExistsError('Choose a new --output-prefix; outputs already exist')
    comm, rank, size = mpi_context()
    if args.parallel_matching and comm is None:
        raise RuntimeError('--parallel-matching requires mpi4py, including for a one-rank test')
    # Fail before expensive random counting if the saved LF calibration is missing.
    if ADD_LF_WEIGHT_COLUMNS:
        read_lf_fit_summary(LF_SUMMARY_CSV)
    if rank == 0:
        print(f"Running with {size} MPI rank(s)")
        print(f'Aperture: {aperture}; minimum recalculated geometric fraction: 0.8')
        print("Loading redMaPPer catalog")
        rm_clus, rm_gal = load_redmapper_catalog(args.rm_input)
        if args.fixed_radius_hmpc is not None:
            rm_clus['FIXED_RADIUS_HMPC'] = np.full(len(rm_clus), args.fixed_radius_hmpc)
        if args.max_clusters:
            rm_clus = rm_clus[:args.max_clusters]
            rm_gal = rm_gal[np.isin(rm_gal['ID'], rm_clus['ID'])]
        print(f"redMaPPer clusters: {len(rm_clus):,}")
        print(f"redMaPPer member rows: {len(rm_gal):,}")

        if not args.parallel_matching:
            print("Loading BGS catalog")
            bgs = load_bgs_catalog(BGS_CATALOG)
            print(f"BGS rows: {len(bgs):,}")
            bgs_matched = match_bgs_to_clusters_projected(rm_clus, bgs)
            if not len(bgs_matched):
                raise ValueError('No matched BGS candidates')
            bgs_matched = attach_redmapper_member_match(bgs_matched, rm_gal)
            del bgs
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    else:
        rm_clus = None
        rm_gal = None
        bgs_matched = None

    if args.parallel_matching:
        bgs_matched = match_clusters_shared(rm_clus, rm_gal, comm, BGS_CATALOG,
                                           Path(str(prefix)+'_matching_shards'),
                                           args.match_batch_size)
    if rank == 0:
        print(f'Matched cluster/BGS pairs: {len(bgs_matched):,}', flush=True)
        print(f'RM member pairs: {np.count_nonzero(bgs_matched["RM_gal_flag"]):,}', flush=True)
    del rm_gal

    if comm is not None:
        rm_clus = comm.bcast(rm_clus, root=0)

    geo = compute_geo_fraction_parallel(rm_clus, comm, rank, size)

    if rank == 0:
        geo['COVERAGE_ACCEPTED'] = geometric_coverage_mask(geo)
        pair_ids, pair_counts = np.unique(bgs_matched['ID'], return_counts=True)
        count_map = dict(zip(pair_ids, pair_counts))
        geo['N_MATCHED_PAIRS'] = [count_map.get(cid, 0) for cid in geo['ID']]
        prefix.parent.mkdir(parents=True, exist_ok=True)
        geo.write(coverage_path, overwrite=False)
        coverage_audit = dict(minimum=MIN_GEOMETRIC_FRACTION, clusters_input=len(geo),
                              clusters_accepted=int(np.sum(geo['COVERAGE_ACCEPTED'])),
                              clusters_rejected=int(np.sum(~geo['COVERAGE_ACCEPTED'])),
                              table=str(coverage_path), aperture=aperture)
        geo_join = geo[
            [
                "ID",
                "angRad_deg",
                "sq_deg",
                'N_RANDOM_EXPECTED_PER_FILE',
                "N_random_total",
                "N_random_files_GEOMETRIC_FRACTION",
                "GEOMETRIC_FRACTION",
            ]
        ]
        bgs_matched = join(bgs_matched, geo_join, keys="ID", join_type="left")
        geo_values = np.asarray(bgs_matched["GEOMETRIC_FRACTION"], dtype=float)
        n_missing_geo = np.count_nonzero(~np.isfinite(geo_values))
        print(f"Rows missing GEOMETRIC_FRACTION after join: {n_missing_geo:,}")
        accepted = geometric_coverage_mask(bgs_matched)
        print(f'Coverage >=80%: keeping {accepted.sum():,}/{len(accepted):,} candidate pairs; '
              f'{coverage_audit["clusters_accepted"]:,}/{len(geo):,} input clusters', flush=True)
        bgs_matched = bgs_matched[accepted]
        if not len(bgs_matched):
            raise ValueError(f'No candidates pass coverage >=80%; inspect {coverage_path}')
        print("Applying cluster-level LF weights and recomputing TOTAL_WEIGHT")
        bgs_matched = add_lf_weight_columns(bgs_matched)
        print(
            "LF_WEIGHT percentiles: "
            f"{np.nanpercentile(np.asarray(bgs_matched['LF_WEIGHT'], dtype=float), [0, 16, 50, 84, 100])}"
        )
        print("Computing continuum and unweighted / geometry+completeness / LF richness stages")
        bgs_matched, richness_audit = append_richness_to_matched(
            bgs_matched, OUTPUT_DIR / "weight_diagnostics",
            counts_only=args.counts_only,
        )
        richness_audit['geometric_selection'] = coverage_audit
        bgs_matched.meta['APERTURE'] = aperture
        bgs_matched.meta['GEOMIN'] = MIN_GEOMETRIC_FRACTION
        prefix.parent.mkdir(parents=True, exist_ok=True)
        with paths[0].open("xb") as handle:
            pickle.dump(bgs_matched, handle, protocol=pickle.HIGHEST_PROTOCOL)
        bgs_matched.write(paths[1], overwrite=False)
        paths[2].write_text(json.dumps(richness_audit, indent=2, allow_nan=False) + "\n")
        print(f"Saved: {paths}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(None))
    except Exception:
        import traceback
        traceback.print_exc()
        comm, rank, size = mpi_context()
        if comm is not None and size > 1:
            comm.Abort(1)
        raise
