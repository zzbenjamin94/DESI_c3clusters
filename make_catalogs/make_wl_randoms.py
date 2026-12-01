"""Prepare approximate lens randoms: BGS positions intersected with occupied RM pixels."""
import argparse
import json
from pathlib import Path
import sys

import healpy as hp
import numpy as np
from astropy.io import fits
from astropy.table import Table
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from richness_relation.prepare_conditional_richness import prepare
from make_catalogs.make_rm_bgs_footprint import contains

ZEDGES = np.array([.10, .18, .24, .35])


def write_pairs(lenses, randoms, output):
    """Write 20 matching lens/random pairs, including pooled-redshift views."""
    pairs = []
    for s in range(1, 6):
        for zbin in [1, 2, 3, None]:
            lm = np.asarray(lenses['SPEC_BIN'] == s)
            rm = np.asarray(randoms['SPEC_BIN'] == s)
            if zbin is None:
                zmin, zmax = ZEDGES[0], ZEDGES[-1]
                suffix = '_pooled'
            else:
                lm &= lenses['Z_BIN'] == zbin
                rm &= randoms['Z_BIN'] == zbin
                zmin, zmax = ZEDGES[zbin-1:zbin+1]
                suffix = ''
            stem = f'specQ{s:02d}_z{zmin:.2f}_{zmax:.2f}'.replace('.', 'p') + suffix
            lens_file, random_file = stem + '.fits', stem + '_rand.fits'
            lenses[lm].write(output / lens_file)
            randoms[rm].write(output / random_file)
            pairs.append(dict(spec_bin=s, z_bin=zbin, lens_file=lens_file,
                              random_file=random_file, n_lenses=int(lm.sum()),
                              n_randoms=int(rm.sum())))
    return pairs


def sample_positions(path, mask, count, rng, chunk):
    """Uniform sampling without replacement using independent random priorities."""
    keys = np.empty(0)
    retained = np.empty((0, 2))
    source_rows = np.empty(0, dtype=np.int64)
    accepted = 0
    with fits.open(path, memmap=True) as hdus:
        data = hdus[1].data
        info = hdus[1].fileinfo()
        if path.stat().st_size < info['datLoc'] + info['datSpan']:
            raise ValueError('Truncated random FITS file')
        for start in range(0, len(data), chunk):
            ra = np.asarray(data['RA'][start:start+chunk], float)
            dec = np.asarray(data['DEC'][start:start+chunk], float)
            selected = np.flatnonzero(contains(mask, ra, dec))
            accepted += len(selected)
            newkeys = rng.random(len(selected))
            # Once full, only candidates beating the current largest priority matter.
            take = newkeys < (keys.max() if len(keys) == count else np.inf)
            selected, newkeys = selected[take], newkeys[take]
            keys = np.concatenate([keys, newkeys])
            retained = np.concatenate([retained, np.column_stack([ra[selected], dec[selected]])])
            source_rows = np.concatenate([source_rows, start + selected])
            if len(keys) > count:
                idx = np.argpartition(keys, count-1)[:count]
                keys, retained, source_rows = keys[idx], retained[idx], source_rows[idx]
            print(f'Rows inspected: {min(start+chunk,len(data)):,}/{len(data):,}; in mask: {accepted:,}', flush=True)
        input_rows = len(data)
    if len(keys) < count:
        raise ValueError(f'Need {count} unique random rows; only {accepted} pass mask')
    order = rng.permutation(count)
    return retained[order], source_rows[order], accepted, input_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lenses', type=Path, default=ROOT/'catalogs/bgs_clus_RM_gal_matched_with_weights.fits')
    p.add_argument('--randoms', type=Path, default=ROOT/'catalogs/BGS_BRIGHT_0_full.ran.fits')
    p.add_argument('--mask', type=Path, default=ROOT/'catalogs/approx_rm_bgs_footprint/approx_rm_bgs_occupied_nside16.fits')
    p.add_argument('--output', type=Path, default=ROOT/'catalogs/wl_randoms_spec5_z3_approx_nside16')
    p.add_argument('--plots', type=Path, default=ROOT/'plots/wl_randoms_spec5_z3_approx_nside16')
    p.add_argument('--per-lens', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--chunk', type=int, default=500000)
    p.add_argument('--bin-reference', type=Path, help='Previous summary.json with fixed richness/redshift edges')
    a = p.parse_args()
    if a.per_lens < 1 or a.chunk < 1:
        p.error('per-lens and chunk must be positive')
    if a.output.exists():
        raise FileExistsError(f'Refusing to replace output directory: {a.output}')
    rng = np.random.default_rng(a.seed)
    mask, header = hp.read_map(str(a.mask), h=True, nest=False)
    if dict(header).get('COORDSYS') != 'C':
        raise ValueError('Expected equatorial mask')
    cols = ['ID','RA_central','DEC_central','Z_SPEC_central','LAMBDA',
            'lambda_spec_noproj_weighted','GEOMETRIC_FRACTION','LF_WEIGHT']
    with fits.open(a.lenses, memmap=True) as hdus:
        table = Table({key: hdus[1].data[key] for key in cols})
    sample, audit = prepare(table)
    ids, first, inv = np.unique(np.asarray(table['ID']).astype(str), return_index=True, return_inverse=True)
    for key in ['RA_central','DEC_central']:
        vals = np.asarray(table[key], float)
        if not np.allclose(vals, vals[first][inv], rtol=0, atol=1e-8, equal_nan=True):
            raise ValueError(f'Inconsistent {key} within cluster')
    idx = first[np.searchsorted(ids, sample['ID'])]
    lenses = Table(dict(CLUSTER_ID=sample['ID'], RA=table['RA_central'][idx],
                        DEC=table['DEC_central'][idx], Z=sample['z'],
                        LAMBDA_RM=sample['lambda_rm'], LAMBDA_SPEC=sample['lambda_spec'],
                        GEOMETRIC_FRACTION=sample['GEOMETRIC_FRACTION'], LF_WEIGHT=sample['LF_WEIGHT']))
    n_before_mask = len(lenses)
    lenses = lenses[contains(mask, lenses['RA'], lenses['DEC'])]
    if not len(lenses):
        raise ValueError('No lenses inside supplied mask')
    if a.bin_reference:
        reference = json.loads(a.bin_reference.read_text())
        edges = np.asarray(reference['spec_edges'], float)
        if edges.shape != (6,) or not np.isfinite(edges).all():
            raise ValueError('Expected six finite richness edges')
        if not np.array_equal(reference['z_edges'], ZEDGES):
            raise ValueError('Reference redshift edges differ')
        if np.min(lenses['LAMBDA_SPEC']) < edges[0]:
            raise ValueError('Lens richness below reference lower limit')
    else:
        edges = np.quantile(lenses['LAMBDA_SPEC'], np.linspace(0, 1, 6))
    if np.any(np.diff(edges) <= 0):
        raise ValueError('Tied quantiles: cannot define five distinct richness bins')
    lenses['SPEC_BIN'] = np.searchsorted(edges[1:-1], lenses['LAMBDA_SPEC'], side='right') + 1
    lenses['Z_BIN'] = np.searchsorted(ZEDGES, lenses['Z'], side='right')
    lenses['WEIGHT'] = np.ones(len(lenses))
    positions, rows, accepted, ninput = sample_positions(a.randoms, mask, len(lenses)*a.per_lens, rng, a.chunk)
    parent = np.repeat(np.arange(len(lenses)), a.per_lens)
    rng.shuffle(parent)
    randoms = Table(dict(RANDOM_ID=np.arange(len(parent), dtype=np.int64),
                        BGS_SOURCE_ROW=rows, RA=positions[:,0], DEC=positions[:,1],
                        Z=lenses['Z'][parent], PARENT_CLUSTER_ID=lenses['CLUSTER_ID'][parent],
                        PARENT_LAMBDA_SPEC=lenses['LAMBDA_SPEC'][parent],
                        PARENT_LAMBDA_RM=lenses['LAMBDA_RM'][parent],
                        SPEC_BIN=lenses['SPEC_BIN'][parent], Z_BIN=lenses['Z_BIN'][parent],
                        WEIGHT=np.ones(len(parent))))
    assert len(np.unique(rows)) == len(rows)
    assert contains(mask, randoms['RA'], randoms['DEC']).all()
    assert np.array_equal(np.bincount(parent), np.full(len(lenses), a.per_lens))
    a.output.mkdir(parents=True)
    a.plots.mkdir(parents=True, exist_ok=True)
    for t in [lenses, randoms]:
        t.meta.update(APPROX=True, NSIDE=hp.npix2nside(len(mask)), ORDERING='RING',
                      COORDSYS='C', SEED=a.seed, RPERLENS=a.per_lens,
                      SRCMASK=False, APERCUT=False)
        t['RA'].unit = 'deg'
        t['DEC'].unit = 'deg'
    pairs = write_pairs(lenses, randoms, a.output)
    cells = []
    for s in range(1,6):
        stag = f'specQ{s:02d}'
        for zbin in range(1,4):
            lm = (lenses['SPEC_BIN']==s) & (lenses['Z_BIN']==zbin)
            rm = (randoms['SPEC_BIN']==s) & (randoms['Z_BIN']==zbin)
            name = f'{stag}_z{ZEDGES[zbin-1]:.2f}_{ZEDGES[zbin]:.2f}'.replace('.','p') + '_rand.fits'
            cells.append(dict(spec_bin=s,z_bin=zbin,spec_min=float(edges[s-1]),
                              spec_max=float(edges[s]) if s<5 else None,
                              z_min=float(ZEDGES[zbin-1]),z_max=float(ZEDGES[zbin]),
                              n_lenses=int(lm.sum()),n_randoms=int(rm.sum()),file=name))
    report = dict(inputs={k:str(getattr(a,k).resolve()) for k in ['lenses','randoms','mask']},
                  seed=a.seed,randoms_per_lens=a.per_lens,lens_selection=audit,
                  n_lenses=len(lenses),n_randoms=len(randoms),bgs_rows=ninput,bgs_rows_in_mask=accepted,
                  n_lenses_before_mask=n_before_mask,n_lenses_removed_by_mask=n_before_mask-len(lenses),
                  bin_reference=str(a.bin_reference.resolve()) if a.bin_reference else None,
                  spec_edges=edges.tolist(),z_edges=ZEDGES.tolist(),cells=cells,pairs=pairs,
                  warnings=['Approximate occupied-cluster footprint; not official RM selection.',
                            'No source-survey mask or additional aperture-coverage threshold applied.',
                            'Random richness columns are parent labels, not measured properties.',
                            'Uniform lens weights assumed; reweight/resample if lens stacking weights change.',
                            'Pooled and cell files overlap; do not concatenate pooled files with their redshift slices.'])
    (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    Table(rows=[{**c,'spec_max': c['spec_max'] if c['spec_max'] is not None else np.inf} for c in cells]).write(a.output/'bin_counts.csv',format='ascii.csv')
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    counts = np.array([c['n_lenses'] for c in cells]).reshape(5,3).T
    axes[0].imshow(counts,origin='lower',aspect='auto',cmap='Blues')
    for j in range(3):
        for i in range(5): axes[0].text(i,j,str(counts[j,i]),ha='center',va='center')
    axes[0].set(xticks=range(5),xticklabels=range(1,6),yticks=range(3),
                yticklabels=['0.10-0.18','0.18-0.24','0.24-0.35'],xlabel='Pooled richness quintile',ylabel='Redshift interval')
    bins=np.linspace(.10,.35,31)
    axes[1].hist(lenses['Z'],bins=bins,density=True,histtype='step',lw=2,label='Lenses')
    axes[1].hist(randoms['Z'],bins=bins,density=True,histtype='step',ls='--',label='Randoms')
    axes[1].set(xlabel='Spectroscopic redshift',ylabel='Probability density')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(a.plots/'bin_counts_and_redshift_check.png',dpi=180)
    plt.close(fig)
    print(json.dumps({'n_lenses':len(lenses),'n_randoms':len(randoms),'edges':edges.tolist(),'cell_counts':counts.tolist()},indent=2))


if __name__ == '__main__':
    main()
