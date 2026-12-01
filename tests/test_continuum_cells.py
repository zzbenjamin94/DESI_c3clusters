import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.table import Table
from make_catalogs.spectroscopic_richness import prepare_stages, append_richness_to_matched
from make_catalogs.test_richness_continuum import assign_cells, run


class ContinuumCellTests(unittest.TestCase):
    def sample(self):
        n = 8
        dz = np.linspace(-.049, .049, 200)
        z = np.repeat(np.linspace(.12, .3, n), len(dz))
        return Table(dict(ID=np.repeat(np.arange(n), len(dz)), Z_SPEC_central=z,
                          Z_BGS=z+(1+z)*np.tile(dz,n), LAMBDA=np.repeat(np.arange(n)+20.,len(dz)),
                          COMP_WEIGHT=np.full(len(z),2.), GEOMETRIC_WEIGHT=np.full(len(z),1.5),
                          LF_WEIGHT=np.full(len(z),3.), IS_CENTRAL=np.zeros(len(z),dtype=bool)))

    def test_counts_and_central(self):
        tab = self.sample()
        tab['IS_CENTRAL'][0] = True
        with patch('make_catalogs.spectroscopic_richness.legacy_continuum', side_effect=AssertionError):
            counts, _ = prepare_stages(tab, counts_only=True)
        self.assertEqual(counts['N_candidates'][0],199)
        np.testing.assert_allclose(counts['lambda_spec_proj_geo_comp_lf'],9*counts['N_candidates'])
        self.assertNotIn('lambda_spec_geo_comp_lf',counts.colnames)
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = append_richness_to_matched(tab,Path(tmp),counts_only=True)
        self.assertFalse(np.any(out['CONTINUUM_APPLIED']))

    def test_cells(self):
        tab=Table(dict(Z_SPEC_central=np.linspace(.1,.35,1000),LAMBDA=np.linspace(5,100,1000)))
        labels=assign_cells(tab,100)
        self.assertTrue(np.all(np.bincount(labels)>=100))
        self.assertTrue(np.all(np.bincount(labels)<200))
        tab['LAMBDA']=20.
        tab['Z_SPEC_central']=.2
        self.assertEqual(len(np.unique(assign_cells(tab,100))),1)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.sample().write(root/'input.fits')
            report=run(root/'input.fits',root/'output',target=4,degree=2,window=5,bootstrap=2)
            out=Table.read(root/'output/matched_with_continuum.fits')
            self.assertEqual(len(out),1600)
            self.assertEqual(len(report['cells']),2)
            np.testing.assert_allclose(out['lambda_spec_proj_geo_comp_lf']-
                                       out['continuum_geo_comp_lf'],out['lambda_spec_geo_comp_lf'])
            with self.assertRaises(FileExistsError):
                run(root/'input.fits',root/'output',target=4)


if __name__ == '__main__':
    unittest.main()
