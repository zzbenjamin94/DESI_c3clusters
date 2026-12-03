# Gravity: single-core test, then full MPI matching

## Current production update: RM-selected redshift (2026-12-03)

This supersedes the historical BGS-central selection instructions below.
Select on original `BCG_SPEC_Z` when finite and 0 < z < 1, otherwise
`Z_LAMBDA`. Require 1/6 <= z < 3/11 so the normalized +/-0.1 continuum
window fits within BGS [0.05, 0.4). No spectroscopic-richness cut is made
during matching. Keep the original RM position and this adopted redshift
for aperture conversion, galaxy offsets and cluster LF weights.
`Z_SPEC_central` retains its legacy name but can now contain photo-z:
inspect `CENTER_SOURCE` / `RM_SELECTION_SOURCE` to distinguish them.
BGS candidate positions, redshift and `BGS_CENTER_DZ` are diagnostics only.
The R_LAMBDA aperture and geometric fraction >=0.8 cut remain active.

Do NOT reuse an old intermediary. Submit from the repository root:

```bash
git pull --ff-only origin richness-trend-analysis
qsub -v RM_INPUT=,MAX_CLUSTERS=0 make_catalogs/run_richness_full_gravity.pbs
qstat -u "$USER"
```

This generates a fresh job-specific intermediary and matched catalog.
Refit continuum afterward; do not reuse old continuum values.

## Follow-up after production completes

- Validate the new matched catalog and refit the adaptive z/RM continuum.
- Refit richness relations with RM >20 and corrected spec >5, then conditional distributions.
- Match `catalogs/DR6_cluster-catalog_v1.0.fits` to the production RM sample
  using its RM association flags and RA/DEC, checking redshift consistency,
  duplicates and ambiguous matches. The uploaded filename says DR6, not DR9;
  verify release and column definitions before using masses.
- Retain ACT mass proxy and uncertainties as additional columns, with units
  and calibration provenance. Test the spec/RM richness correlation at fixed
  ACT mass and redshift. Treat SZ mass as an independent proxy, not as
  perfectly projection-free; account for mass scatter and sample selection.

## Pull

```bash
cd ~/DESI/Projection
git status --short
git pull --ff-only origin richness-trend-analysis
```

If local changes block pulling, stop and preserve them; do not reset them.
Catalogs are not transferred by Git.

## Required files

Inside `catalogs/`:
- `dr8_run_redmapper_v5.10_lgt5_catalog.fit`
- `dr8_run_redmapper_v5.10_lgt5_catalog_members.fit`
- `bgs_direct_lf_logL_global_vmax_schechter_fit_summary.csv`

Inside `/home/yunzhegu/data/desi/dr2/lss/v2/`:
- `BGS_BRIGHT_full.dat.fits`
- `BGS_BRIGHT_0_full.ran.fits` through `BGS_BRIGHT_3_full.ran.fits`

The modified member catalog is not selected. Environment `desi-gravity` and
mpi4py must already work with the compiler/MPI modules in
`environments/gravity/activate.sh`.

## Single-core test

From the repository root:
```bash
qsub make_catalogs/run_richness_smoke_gravity.pbs
qstat -u "$USER"
```

This requests one core, 64 GB, up to three hours in debug. It samples 25 RM
clusters using seed 42, searches BGS centrals, then produces weighted candidates.
The sample can shrink after final spectroscopic-redshift/coverage requirements.
This is a small CLUSTER test, not a small I/O test: full BGS/random inputs are
still read. No promise of a sub-20-minute runtime. Use a compute allocation.

Results: `catalogs/gravity_smoke_JOBID/`, including `run.log`,
`matched_precontinuum.fits` and its richness audit JSON. Look for exit=0,
nonzero matched rows, sensible coverage, and positive finite correction weights.
A failure due to zero coverage/invalid weights requires investigation, not
silently replacing weights with zero or one.

## Full MPI run

### RM-aperture / 80% coverage rerun (2026-12-03)

The default matcher now uses each cluster's catalog `R_LAMBDA`, interpreted
as physical h^-1 Mpc. At the adopted central spectroscopic redshift,
`APERTURE_COMOVING_HMPC = R_LAMBDA * (1 + z)` and
`RM_APERTURE_DEG = degrees(R_LAMBDA / (h * D_A(z)))`.
The same aperture is used for BGS selection and random counts, with the
existing Planck18 cosmology. The physical-distance convention follows
[redMaPPer's angular-diameter-distance conversion](https://github.com/erykoff/redmapper/blob/main/redmapper/cluster.py).
This is not an exact reproduction of the original RM angular aperture at
its photometric redshift; it retains the pipeline's adopted center and spectrum.

Only clusters with finite, newly measured `GEOMETRIC_FRACTION >= 0.8` enter
the final matched catalog. Values above one from random-count fluctuations
are retained, not clipped. The original central selection, LF correction,
fiber weights, broad redshift window and non-exclusive galaxy ownership
are unchanged.

New matched columns:
- `RM_APERTURE_HMPC`: physical aperture, equal to catalog `R_LAMBDA`.
- `APERTURE_COMOVING_HMPC`: equivalent comoving aperture.
- `RM_APERTURE_DEG`: angular radius used for both galaxies and randoms.
- `N_RANDOM_EXPECTED_PER_FILE`: expected random count for this aperture;
  replaces the fixed-radius `Nr_1.5hmpc_expected_per_file` column.

`matched_precontinuum_cluster_coverage.fits` records every input cluster,
including rejected and zero-pair clusters, with `COVERAGE_ACCEPTED` and
`N_MATCHED_PAIRS`. The final FITS excludes low-coverage clusters; diagnostic
matching shards are made before the coverage cut and must not be analyzed
as the final sample. The richness audit JSON reports coverage selection.

Use the existing full-run command below; its job-specific output directory
preserves previous runs. An existing combined cluster/member intermediary
may be reused via `qsub -v RM_INPUT=/absolute/path/to/redmapper_catalog_mem_combined.pkl`.
It must contain `R_LAMBDA`; invalid/missing radii cause an explicit failure.
Do not reuse old random coverage or continuum predictions. This launcher
uses `--counts-only`: refit the continuum from the new matched file afterward.

After checking the smoke test:
```bash
qsub make_catalogs/run_richness_full_gravity.pbs
qstat -u "$USER"
```

Eight ranks, one node, 128 GB, 24-hour cap (not a runtime estimate).
The intermediary preparation is serial. The matching stage reads BGS once on
rank zero and shares its filtered numeric columns using MPI shared memory.
Clusters are assigned round-robin to all ranks, with at most one cluster
difference in assigned counts; each rank processes batches of 100. Each rank
has a private SkyCoord and spatial tree. This is NOT zero-copy for every
intermediate array, and RAM/runtime must be measured on Gravity. The earlier
central-preparation stage separately reads BGS; only the matching stage is
read-once. Multi-node matching is rejected explicitly.

Batch shards are saved beside the output prefix in `*_matching_shards/`, with
`matching_summary.json` giving ownership, pair counts and per-rank times.
These shards are not an automatic resume mechanism. Final merging and weights
remain on rank zero. The four random files still use four active counting ranks,
and are not loaded eight times. The launcher follows PBS_NP.
Outputs are under `catalogs/gravity_full_JOBID/`. Existing catalogs are not
overwritten. Native MPI and PBS submission must be validated on Gravity; the
local tests do not establish remote compatibility.

### Eight-rank validation on the same smoke sample

For a NEW 200-cluster test (not reusing the 25-cluster intermediary):

```bash
qsub -N richness-200 -q debug -l nodes=1:ppn=8,mem=128gb,walltime=03:00:00 \
  -v MAX_CLUSTERS=200,RM_INPUT= \
  make_catalogs/run_richness_full_gravity.pbs
```

The empty RM_INPUT requests fresh intermediary preparation. There may be fewer
than 200 final clusters after spectroscopic-redshift and matching selections.
Output is still named `catalogs/gravity_full_JOBID/`; the log records the limit.
This run builds the intermediary serially, then matches across eight ranks.
It produces pre-continuum richness, not a final continuum-subtracted catalog.

Run this before full production. It reuses the previous intermediary, avoiding
another central-preparation run. Replace the path if using a different smoke job.

```bash
RM_INPUT=$(find "$PWD/catalogs" -path '*gravity_smoke_459370*/redmapper_catalog_mem_combined.pkl' -print -quit)
test -f "$RM_INPUT" || { echo "Missing smoke intermediary"; exit 1; }
qsub -q debug -l walltime=03:00:00 \
  -v RM_INPUT="$RM_INPUT",MAX_CLUSTERS=25 \
  make_catalogs/run_richness_full_gravity.pbs
```

Compare the serial and MPI FITS files sorted by `(ID, TARGETID)`: pair IDs,
R_PROJ_HMPC, DZ_CLUSTER, RM_gal_flag, P_member, IS_CENTRAL, and all weight and
richness columns must agree within numerical tolerance. The synthetic test
`tests/mpi_matching_check.py` also compares the parallel matcher against serial:

```bash
mpirun -np 8 "$CONDA_PREFIX/bin/python" tests/mpi_matching_check.py
```

Run MPI checks inside an eight-core compute allocation, not on a login node.

## Continuum after reviewing counts

Inside a single-core compute allocation with the environment activated:
```bash
python make_catalogs/test_richness_continuum.py \
  --input catalogs/gravity_full_JOBID/matched_precontinuum.fits \
  --output catalogs/continuum_tests/gravity_JOBID_n100_d6_w5 \
  --target-clusters 100 --degree 6 --window 5 --bootstrap 100
```

Replace JOBID with the actual ID. Inspect using
`inspect_richness_continuum.ipynb`; do not automatically adopt a configuration
with negative/unstable continua.

## Release mappings and scope

The new companion script and notebook use MEM_MATCH_ID for cluster joins,
LAMBDA_CHISQ for RM richness, BCG_SPEC_Z for SDSS central spectroscopy,
ZSPEC for member spectroscopy, and r-band index 2 of MODEL_MAG/MODEL_MAGERR.
Member ID is retained as RM_MEMBER_ID, not used as the cluster join key.
The distance for central searching uses SDSS z when valid, otherwise Z_LAMBDA;
only BGS/SDSS spectroscopy can become the final cluster redshift.

Central-member identity compares positive PHOTOID values within each cluster.
Matched central members are flagged and excluded from continuum/counts, but
remain in the broad parent catalog. Unmatched BGS candidates are not designated
centrals by position or equal redshift. Review identity-match completeness.
No extra ZWARN/DELTACHI2/SPECTYPE quality cuts have been introduced.
Full runs select final central spectroscopic redshifts in [0.1, 0.35).

PBS syntax follows the Gravity documentation:
https://gravity.sjtu.edu.cn/doc/#/Basic/Job
