# Separate counts and continuum testing

The matching pipeline now supports `--counts-only`. This retains the galaxy
candidate table and three projected (pre-continuum) richness columns without
calling specutils. Existing files are never overwritten. Matching defaults and
the current redmapper_catalog_mem_combined.pkl input dependency are otherwise unchanged: this is not yet
the raw-RM matching rewrite.

## 1. Produce counts once

From the repository root, with the configured Gravity environment activated:

```bash
python make_catalogs/projection_match_catalogs.py --counts-only \
  --output-prefix catalogs/bgs_matched_precontinuum_v1
```

The same arguments work with the site's approved MPI launcher. Matching still
requires the configured RM intermediary, BGS full data, randoms and saved LF fit.
No LF refit is performed. All counts use the existing science redshift and offset
cuts, rather than every galaxy in the broad parent matching aperture.

Pre-continuum columns are `lambda_spec_proj_unweighted`,
`lambda_spec_proj_geo_comp`, and `lambda_spec_proj_geo_comp_lf`.

## 2. Compare narrower stacks

```bash
python make_catalogs/test_richness_continuum.py \
  --input catalogs/bgs_matched_precontinuum_v1.fits \
  --output catalogs/continuum_tests/n100_d6_w5 \
  --target-clusters 100 --degree 6 --window 5 --bootstrap 100
```

An identity-based boolean `IS_CENTRAL` is honored for both counts and continuum.
Without it, the test refuses to run by default. For exploratory comparisons of
legacy catalogs only, add `--allow-missing-central`; that retains their existing
central treatment and records the limitation. Neither `central_flag` (proximity)
nor equal redshifts is used as an identity substitute. The existing matching
pipeline does not yet construct this new identity flag.

Cells recursively median-split in redshift and log RM richness. Each leaf normally
contains 100--199 clusters for target 100; ties can produce larger cells. A sample
smaller than the target remains one cell. Cell definitions use clusters with
selected candidate galaxies, not the number of galaxy rows. Try targets 200 and
400, with separate output directories; compare polynomial degree as well.

The continuum uses the existing normalized-offset histogram, excludes
[-0.02, 0.02] from fitting, and defaults to degree 6 and a five-bin median window.
Completeness corrections for the background are pooled within each new cell.
Bootstrap draws resample whole clusters with replacement, holding cells fixed.
Bands describe continuum uncertainty only, not all richness error sources.

## 3. Inspect before adopting

Open `make_catalogs/inspect_richness_continuum.ipynb` and set `RUN`/`RUNS`.
Each candidate directory contains:

- `precontinuum_clusters.fits`: before-subtraction counts and cell assignments.
- `cluster_richness.fits`: before/after counts, continuum subtraction and weights.
- `matched_with_continuum.fits`: all parent rows with cluster results attached.
- `summary.json`: input/configuration, cell ranges, continuum arrays and warnings.
- `continuum_cell_*.png`: measured stacks, fitted continuum and optional bands.

Post-subtraction columns are `lambda_spec_unweighted`, `lambda_spec_geo_comp`,
and `lambda_spec_geo_comp_lf`. Their differences from projected counts equal
the corresponding `continuum_*` columns. Missing-cluster results remain unavailable,
not zero. Negative continuum or richness values are flagged, not clipped.

The reported sideband statistic is descriptive, NOT a calibrated chi-square
p-value: normalized histogram bins are correlated and smoothing changes the fit.
Inspect stability of final richness across configurations, bootstrap uncertainty,
and unphysical oscillations. Sideband agreement alone does not validate the
extrapolation beneath the cluster peak. No automatic best-configuration selection
or production overwrite is performed.
