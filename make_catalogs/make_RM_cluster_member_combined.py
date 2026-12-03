"""Prepare the DR8 v5.10 lgt5 intermediary from raw cluster/member catalogs."""
import argparse
from pathlib import Path
import pickle
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table, join

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from make_catalogs.projection_match_catalogs import load_bgs_catalog, select_bgs_centers, BGS_CATALOG

Z_MIN = 1 / 6
Z_MAX = 3 / 11


def adopted_rm_redshift(zspec, photo):
    """RM/SDSS spectroscopy first; photo-z fallback, never a BGS replacement."""
    zspec = np.ma.asarray(zspec, dtype=float).filled(np.nan)
    photo = np.ma.asarray(photo, dtype=float).filled(np.nan)
    valid = np.isfinite(zspec) & (zspec > 0) & (zspec < 1)
    return np.where(valid, zspec, photo), np.where(valid, 'SDSS_SPEC', 'RM_PHOTO')


def read_rm(clusters_path, members_path, max_clusters=0, seed=42):
    """Map this release explicitly; member ID is NOT the cluster join key."""
    with fits.open(clusters_path, memmap=True) as hdus:
        d = hdus[1].data
        zspec = np.asarray(d['BCG_SPEC_Z'], dtype=float)
        z, redshift_source = adopted_rm_redshift(zspec, d['Z_LAMBDA'])
        # Full +/-0.1 normalized-redshift continuum window stays in BGS [0.05,0.4).
        selected = np.flatnonzero(np.isfinite(z) & (z >= Z_MIN) & (z < Z_MAX))
        if max_clusters and len(selected) > max_clusters:
            selected = np.sort(np.random.default_rng(seed).choice(selected, max_clusters, replace=False))
        c = Table()
        for dest, source in [('ID','MEM_MATCH_ID'), ('LAMBDA','LAMBDA_CHISQ'),
                             ('RA','RA'), ('DEC','DEC'), ('Z_SPEC','BCG_SPEC_Z'),
                             ('Z_LAMBDA','Z_LAMBDA'), ('R_LAMBDA','R_LAMBDA'),
                             ('OBJID_central','PHOTOID')]:
            c[dest] = d[source][selected]
        c['MODEL_MAG_R_central'] = d['MODEL_MAG'][selected, 2]
        c['MODEL_MAGERR_R_central'] = d['MODEL_MAGERR'][selected, 2]
        c['RM_SELECTION_Z'] = z[selected]
        c['RM_SELECTION_SOURCE'] = redshift_source[selected]
    with fits.open(members_path, memmap=True) as hdus:
        d = hdus[1].data
        selected = np.flatnonzero(np.isin(d['MEM_MATCH_ID'], c['ID']))
        m = Table()
        for dest, source in [('ID','MEM_MATCH_ID'), ('RM_MEMBER_ID','ID'),
                             ('OBJID_member','PHOTOID'), ('RA_member','RA'),
                             ('DEC_member','DEC'), ('Z_SPEC_member','ZSPEC'),
                             ('R_member','R'), ('P_member','P')]:
            m[dest] = d[source][selected]
        m['MODEL_MAG_R_member'] = d['MODEL_MAG'][selected, 2]
        m['MODEL_MAGERR_R_member'] = d['MODEL_MAGERR'][selected, 2]
    if not len(c) or not len(m):
        raise ValueError('No RM clusters/members selected')
    if len(np.unique(c['ID'])) != len(c):
        raise ValueError('Duplicate cluster MEM_MATCH_ID')
    return c, m


def prepare(clusters_path, members_path, bgs_path, output, max_clusters=0, seed=42):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    c, m = read_rm(clusters_path, members_path, max_clusters, seed)
    centers = select_bgs_centers(c, load_bgs_catalog(bgs_path))
    c = join(c, centers, keys='ID', join_type='left')
    # Keep the RM center and adopted RM redshift; BGS matches are diagnostics only.
    c['RA_central'] = c['RA']
    c['DEC_central'] = c['DEC']
    c['Z_SPEC_central'] = c['RM_SELECTION_Z']
    c['CENTER_SOURCE'] = c['RM_SELECTION_SOURCE']
    c['BGS_CENTER_DZ'] = (c['Z_BGS_CENTER']-c['RM_SELECTION_Z'])/(1+c['RM_SELECTION_Z'])
    combined = join(c, m, keys='ID', join_type='inner')
    # Compare photometric object IDs within the same cluster, not redshifts.
    combined['IS_CENTRAL_MEMBER'] = ((combined['OBJID_central'] > 0) &
                                    (combined['OBJID_central'] == combined['OBJID_member']))
    if not len(combined):
        raise ValueError('No RM-selected clusters/members in continuum-safe [1/6, 3/11)')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as f:
        pickle.dump(combined, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved {output}: {len(np.unique(combined["ID"]))} clusters, {len(combined)} member rows', flush=True)
    return combined


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clusters', type=Path, default=ROOT/'catalogs/dr8_run_redmapper_v5.10_lgt5_catalog.fit')
    p.add_argument('--members', type=Path, default=ROOT/'catalogs/dr8_run_redmapper_v5.10_lgt5_catalog_members.fit')
    p.add_argument('--bgs', type=Path, default=BGS_CATALOG)
    p.add_argument('--output', type=Path, default=ROOT/'catalogs/redmapper_catalog_mem_combined.pkl')
    p.add_argument('--max-clusters', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.max_clusters < 0:
        p.error('--max-clusters must be >= 0')
    prepare(a.clusters, a.members, a.bgs, a.output, a.max_clusters, a.seed)
