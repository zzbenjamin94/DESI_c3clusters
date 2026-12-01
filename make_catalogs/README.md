# Catalog pipeline

## Current richness workflow

1. `validate_dr2_catalogs.py`: check BGS data/random inputs and columns.
2. `make_RM_cluster_member_combined.py` (or its `.ipynb` companion): construct the RM intermediary from the lgt5 release.
3. `postprocess_RM_SDSS_names.py`: compatibility helper for intermediary schemas.
4. `projection_match_catalogs.py`: match candidates, geometric coverage, fiber/LF
   weights, and optional pre-continuum counts (`--counts-only`).
5. `spectroscopic_richness.py`: shared counting/subtraction implementation.
6. `diagnose_richness_weights.py`: validate weights before richness calculation.
7. `test_richness_continuum.py`: test narrower continuum cells independently.
8. `inspect_richness_continuum.ipynb`: review continuum diagnostics and catalogs.

See `CONTINUUM_WORKFLOW.md` for commands and current central-identity limitations.
See `GRAVITY_RUN.md` for pulling, a single-core PBS test, and a four-rank full run.

## Supporting tools retained

- `compute_geo_fraction_mpi.py`, `patch_geo_fraction_to_matched_catalog.py`:
  standalone geometric-coverage calculation and patching existing catalogs.
- `fit_luminosity_function_weights.ipynb`: provenance/reproduction of the LF fit.
- `update_lf_reference_rm_adjusted.py`: reproduce the revised LF reference.
- `k-correction.ipynb`: supporting photometric correction analysis.
- `make_rm_bgs_footprint.py`, `make_wl_randoms.py`, `RM_BGS_FOOTPRINT.md`:
  current weak-lensing lens/random preparation.

Catalog data remain in the repository-level `catalogs/` directory. No catalog
was moved during this cleanup; there were none inside `make_catalogs/`.

## Archive

`old/` preserves superseded scripts and historical notebooks. These are retained
for provenance, not current entry points. Their original paths and assumptions
have not been rewritten; restore to the original location before attempting
historical reproduction. No files were deleted.
