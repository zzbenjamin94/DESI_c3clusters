"""Build approximate binary coverage from unique matched cluster centers.

Not an official RM mask: empty pixels can reflect sparse sampling.
No interpolation, dilation, or cluster-density weighting is applied.
"""
import argparse
import json
from pathlib import Path

import healpy as hp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]


def contains(mask, ra, dec):
    """Apply a RING, equatorial binary mask to degree-valued coordinates."""
    ra, dec = np.broadcast_arrays(np.asarray(ra, float), np.asarray(dec, float))
    valid = np.isfinite(ra) & np.isfinite(dec) & (np.abs(dec) <= 90)
    selected = np.zeros(ra.shape, dtype=bool)
    pix = hp.ang2pix(hp.npix2nside(len(mask)), ra[valid] % 360,
                    dec[valid], lonlat=True, nest=False)
    selected[valid] = np.asarray(mask)[pix] > 0
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'catalogs/bgs_clus_RM_gal_matched_with_weights.fits')
    p.add_argument('--output', type=Path, default=ROOT / 'catalogs/approx_rm_bgs_footprint')
    p.add_argument('--plots', type=Path, default=ROOT / 'plots/approx_rm_bgs_footprint')
    p.add_argument('--nsides', type=int, nargs='+', default=[8, 16, 32])
    p.add_argument('--input-kind', choices=['matched', 'redmapper'], default='matched')
    args = p.parse_args()
    if any(not hp.isnsideok(n) for n in args.nsides):
        p.error('Invalid HEALPix NSIDE')
    with fits.open(args.input, memmap=True) as hdus:
        data = hdus[1].data
        ids, first, inverse = np.unique(data['ID'], return_index=True, return_inverse=True)
        cols = {}
        names = (['RA', 'DEC', 'Z_LAMBDA', 'LAMBDA'] if args.input_kind == 'redmapper'
                 else ['RA_central', 'DEC_central', 'Z_SPEC_central', 'LAMBDA'])
        for name in names:
            values = np.asarray(data[name], float)
            centers = values[first].copy()
            if not np.allclose(values, centers[inverse], rtol=0, atol=1e-8, equal_nan=True):
                raise ValueError(f'Inconsistent cluster-level values: {name}')
            cols[name] = centers
        input_rows = len(data)
    ra, dec, z, richness = [cols[k] for k in cols]
    use = np.isfinite(ra) & np.isfinite(dec) & (np.abs(dec) <= 90)
    selection = 'All finite catalog sky positions; no redshift or richness cut for angular support'
    if args.input_kind == 'matched':
        use &= (np.isfinite(z) & (z >= .10) & (z < .35)
                & np.isfinite(richness) & (richness >= 20))
        selection = '0.10 <= Z_SPEC_central < 0.35; LAMBDA >= 20; finite coordinates'
    ra, dec = ra[use] % 360, dec[use]
    if not len(ra):
        raise ValueError('No selected cluster centers')
    args.output.mkdir(parents=True, exist_ok=True)
    args.plots.mkdir(parents=True, exist_ok=True)
    report = dict(input=str(args.input.resolve()), input_rows=input_rows,
                  unique_clusters=len(ids), selected_clusters=len(ra),
                  selection=selection, input_kind=args.input_kind,
                  coordinates='ICRS/equatorial degrees', ordering='RING',
                  provisional_default_nside=16,
                  warning='Occupied-cluster approximation, not official RM selection. Intersect with vetoed BGS random positions; no density weighting.',
                  maps=[])
    for nside in args.nsides:
        pix = hp.ang2pix(nside, ra, dec, lonlat=True)
        counts = np.bincount(pix, minlength=hp.nside2npix(nside))
        mask = (counts > 0).astype(np.int16)
        assert contains(mask, ra, dec).all()
        stem = 'approx_rm_public_occupied' if args.input_kind == 'redmapper' else 'approx_rm_bgs_occupied'
        path = args.output / f'{stem}_nside{nside}.fits'
        extra = [('APPROX', True), ('NCLUS', len(ra)), ('CATTYPE', args.input_kind)]
        if args.input_kind == 'matched':
            extra += [('ZMIN', .10), ('ZMAX', .35), ('RMMIN', 20.)]
        hp.write_map(str(path), mask, nest=False, coord='C', dtype=np.int16,
                     column_names=['APPROX_MASK'], overwrite=True,
                     extra_header=extra)
        area = float(mask.sum() * hp.nside2pixarea(nside, degrees=True))
        report['maps'].append(dict(nside=nside, file=str(path), occupied_pixels=int(mask.sum()),
                                  coarse_pixel_area_deg2=area,
                                  pixel_area_deg2=float(hp.nside2pixarea(nside, degrees=True)),
                                  median_clusters_per_occupied_pixel=float(np.median(counts[counts > 0]))))
        display = np.where(mask > 0, 1., hp.UNSEEN)
        hp.mollview(display, coord='C', cbar=False, min=0, max=1,
                    title=f'Approximate {args.input_kind} footprint: NSIDE={nside}',
                    cmap='Blues', bgcolor='white', badcolor='white')
        hp.projscatter(ra, dec, lonlat=True, s=1, color='darkred', alpha=.4)
        hp.graticule()
        plt.savefig(args.plots / f'{stem}_nside{nside}.png', dpi=180, bbox_inches='tight')
        plt.close()
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
