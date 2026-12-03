"""Run with mpiexec -n 1/2/8 python tests/mpi_matching_check.py.

Tiny deterministic end-to-end MPI matching equivalence test, no survey files.
"""
from pathlib import Path
import sys
import tempfile
import shutil
from unittest.mock import patch

import numpy as np
from astropy.table import Table
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_catalogs import projection_match_catalogs as pipeline


def fixture():
    clusters = Table(dict(ID=[1,2,3], RA_central=[10.,10.01,90.],
                          DEC_central=[0.,0.,0.], Z_SPEC_central=[.15,.25,.3],
                          LAMBDA=[10.,30.,50.], R_LAMBDA=[.5,.8,1.]))
    bgs = Table(dict(TARGETID=[100,101,102,103], RA_BGS=[10.,10.01,10.02,180.],
                     DEC_BGS=[0.,0.,0.,0.], Z_BGS=[.15,.25,.6,.2],
                     PROB_OBS=[1.,.5,.8,1.], COMP_WEIGHT=[1.,2.,1.25,1.]))
    members = Table(dict(ID=[1,2], RA_member=[10.,10.01], DEC_member=[0.,0.],
                         Z_SPEC_member=[.15,.25], P_member=[1.,.9],
                         IS_CENTRAL_MEMBER=[True,False]))
    return clusters, bgs, members


def run():
    comm = MPI.COMM_WORLD
    c,b,m = fixture()
    directory = tempfile.mkdtemp(prefix='mpi_matching_') if comm.rank == 0 else None
    directory = Path(comm.bcast(directory, root=0))
    def loader(path):
        assert comm.rank == 0, 'BGS loaded on a worker rank'
        return b.copy()
    with patch.object(pipeline, 'load_bgs_catalog', side_effect=loader) as mocked:
        actual = pipeline.match_clusters_shared(c if comm.rank == 0 else None,
                    m if comm.rank == 0 else None, comm, directory/'unused',
                    directory/'shards', batch_size=1)
        assert mocked.call_count == (1 if comm.rank == 0 else 0)
    if comm.rank == 0:
        expected = pipeline.attach_redmapper_member_match(
            pipeline.match_bgs_to_clusters_projected(c,b),m)
        expected.sort(['ID','TARGETID'])
        assert expected.colnames == actual.colnames
        for name in expected.colnames:
            np.testing.assert_allclose(actual[name],expected[name],rtol=1e-12,atol=1e-12)
        for result in (expected, actual):
            result['GEOMETRIC_FRACTION'] = .8
            result['LF_WEIGHT'] = .7
        ew, aw = pipeline.add_weight_columns(expected), pipeline.add_weight_columns(actual)
        np.testing.assert_allclose(ew['TOTAL_WEIGHT'],aw['TOTAL_WEIGHT'])
        print(f'PASS: {comm.size} ranks, pairs/flags/separations/weights match serial',flush=True)
    comm.Barrier()
    if comm.rank == 0:
        shutil.rmtree(directory)


if __name__ == '__main__':
    try:
        run()
    except Exception:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
