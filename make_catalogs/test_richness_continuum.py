"""Fit candidate continuum configurations without repeating galaxy matching.

Each run writes a NEW directory. Inspect diagnostics before adopting its catalog.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from astropy.table import Table, vstack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from make_catalogs.spectroscopic_richness import (
    append_richness_to_matched, candidate_mask, floats, legacy_continuum,
    prepare_stages,
)
from tools.richness_selection import make_redshift_offset_bins, normalized_redshift_offset


def assign_cells(clusters, target=100):
    """Median-split in normalized (z, log RM richness); never split tied values.

    Target is the minimum leaf population, not an exact population guarantee.
    """
    if target < 2:
        raise ValueError('target must be at least 2 clusters')
    z, richness = floats(clusters, 'Z_SPEC_central'), floats(clusters, 'LAMBDA')
    if np.any(~np.isfinite(z) | ~np.isfinite(richness) | (richness <= 0)):
        raise ValueError('Cell coordinates must be finite with positive RM richness')
    x = np.column_stack((z, np.log(richness)))
    span = np.ptp(x, axis=0)
    x /= np.where(span > 0, span, 1)
    labels = np.full(len(x), -1, dtype=int)
    leaves = []

    def split(indices):
        if len(indices) >= 2 * target:
            for axis in np.argsort(-np.ptp(x[indices], axis=0)):
                order = indices[np.argsort(x[indices, axis], kind='stable')]
                possible = np.arange(target, len(order) - target + 1)
                possible = possible[x[order[possible - 1], axis] < x[order[possible], axis]]
                if len(possible):
                    mid = possible[np.argmin(abs(possible - len(order) / 2))]
                    split(order[:mid])
                    split(order[mid:])
                    return
        labels[indices] = len(leaves)
        leaves.append(indices)

    split(np.arange(len(x)))
    return labels


def run(input_path, output, target=100, degree=6, window=5, bootstrap=0, seed=42,
        allow_missing_central=False):
    if degree < 0 or window < 1 or window % 2 != 1 or bootstrap < 0:
        raise ValueError('Require degree >= 0, positive odd window, bootstrap >= 0')
    table = Table.read(input_path)
    if 'IS_CENTRAL' not in table.colnames and not allow_missing_central:
        raise ValueError('Missing identity-based IS_CENTRAL. For legacy exploration only, '
                         'explicitly pass --allow-missing-central; no position/redshift fallback is used.')
    clusters, _ = prepare_stages(table, counts_only=True)
    labels = assign_cells(clusters, target)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    bins = make_redshift_offset_bins()
    rng = np.random.default_rng(seed)
    parent_ids = np.asarray(table['ID']).astype(str)
    reports, parts, annotated = [], [], []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for cell in np.unique(labels):
        members = clusters[labels == cell]
        ids = np.asarray(members['ID']).astype(str)
        parent = table[np.isin(parent_ids, ids)]
        selected = parent[candidate_mask(parent)]
        offsets = normalized_redshift_offset(selected)
        counts, _ = np.histogram(offsets, bins.bin_boundaries)
        side = abs(bins.bin_centers) > .02
        if np.count_nonzero(counts[side]) <= degree + 1:
            raise ValueError(f'Cell {cell}: insufficient populated sidebands; increase target')

        def estimator(edges, centers, values):
            return legacy_continuum(edges, centers, values, degree=degree, median_window=window)

        fitted, audit = prepare_stages(parent, estimator)
        result, _ = append_richness_to_matched(parent, output / 'weight_diagnostics', estimator)
        fitted['CONTINUUM_CELL'] = cell
        result['CONTINUUM_CELL'] = cell
        parts.append(fitted)
        annotated.append(result)
        pdf = counts / (len(offsets) * bins.bin_widths)
        continuum = np.asarray(audit['continuum_pdf'])
        curves = []
        selected_ids = np.asarray(selected['ID']).astype(str)
        groups = [offsets[selected_ids == key] for key in ids]
        for _ in range(bootstrap):
            draws = rng.integers(0, len(groups), size=len(groups))
            curves.append(estimator(bins.bin_boundaries, bins.bin_centers,
                                    np.concatenate([groups[j] for j in draws])))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.stairs(pdf, bins.bin_boundaries, color='black', label='Candidates')
        ax.plot(bins.bin_centers, continuum, label='Continuum')
        if curves:
            lo, hi = np.percentile(curves, [16, 84], axis=0)
            ax.fill_between(bins.bin_centers, lo, hi, alpha=.25, label='Cluster bootstrap 68%')
        ax.axvspan(-.02, .02, alpha=.08, color='gray')
        ax.set(xlabel=r'$(z_{\mathrm{BGS}}-z_{\mathrm{central}})/(1+z_{\mathrm{central}})$',
               ylabel='Probability density', title=f'Cell {cell}: {len(ids)} clusters')
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f'continuum_cell_{cell:03d}.png', dpi=160)
        plt.close(fig)
        # Descriptive sideband residual only, not a calibrated goodness-of-fit p-value.
        expected = len(offsets) * continuum * bins.bin_widths
        audit.update(cell=int(cell), clusters=len(ids),
                     z_range=[float(min(members['Z_SPEC_central'])), float(max(members['Z_SPEC_central']))],
                     richness_range=[float(min(members['LAMBDA'])), float(max(members['LAMBDA']))],
                     sideband_neyman_stat=float(np.sum((counts[side]-expected[side])**2 /
                                                       np.maximum(counts[side], 1))),
                     negative_continuum_bins=int(np.sum(continuum < 0)),
                     bootstrap_replicates=bootstrap,
                     bootstrap_integrals=[float(np.dot(c, bins.bin_widths)) for c in curves])
        reports.append(audit)
        print(f'Cell {cell}: {len(ids)} clusters', flush=True)
    clusters['CONTINUUM_CELL'] = labels
    clusters.write(output / 'precontinuum_clusters.fits')
    vstack(parts, metadata_conflicts='silent').write(output / 'cluster_richness.fits')
    combined = vstack(annotated, metadata_conflicts='silent')
    # Keep excluded/out-of-domain parent clusters too, marked unavailable.
    missing = table[~np.isin(parent_ids, np.asarray(clusters['ID']).astype(str))].copy()
    if len(missing):
        missing['CONTINUUM_CELL'] = -1
        missing['RICHNESS_AVAILABLE'] = False
        missing['CONTINUUM_APPLIED'] = False
        missing['RICHNESS_ANALYSIS_ROW'] = False
        for key in combined.colnames:
            if key.startswith(('lambda_spec', 'continuum_', 'stored_')):
                missing[key] = np.full(len(missing), np.nan)
        combined = vstack([combined, missing], metadata_conflicts='silent')
    combined.meta['CONTDEG'], combined.meta['CONTWIN'] = degree, window
    combined.write(output / 'matched_with_continuum.fits')
    report = dict(input=str(Path(input_path).resolve()), target_min_clusters=target,
                  degree=degree, median_window=window, seed=seed, cells=reports,
                  central_exclusion='IS_CENTRAL' if 'IS_CENTRAL' in table.colnames else 'not_available',
                  status='candidate_configuration_requires_review',
                  warnings=['Bootstrap is conditional on fixed cells and weights.',
                            'Sideband agreement does not validate extrapolation under the central peak.',
                            'Negative continuum and richness values are flagged, not clipped.'])
    (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target-clusters', type=int, default=100)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--window', type=int, default=5)
    p.add_argument('--bootstrap', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--allow-missing-central', action='store_true')
    a = p.parse_args()
    run(a.input, a.output, a.target_clusters, a.degree, a.window, a.bootstrap, a.seed,
        a.allow_missing_central)
