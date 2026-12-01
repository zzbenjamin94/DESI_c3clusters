#!/usr/bin/env bash
# Source from a PBS bash shell; use the same MPI stack used to build mpi4py.
module load miniforge3/latest
module load compiler/gcc-9.3.0
module load mpi/openmpi-4.1.5_gcc-9.3.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate desi-gravity
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
PYTHON="${CONDA_PREFIX:?Activate desi-gravity}/bin/python"
export PYTHON
"$PYTHON" -c 'import numpy, astropy, scipy; from mpi4py import MPI; print(MPI.Get_library_version())'
