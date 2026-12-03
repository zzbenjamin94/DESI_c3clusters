import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from astropy.table import Table
from make_catalogs.make_RM_cluster_member_combined import prepare, adopted_rm_redshift, Z_MIN, Z_MAX
from make_catalogs.projection_match_catalogs import load_redmapper_catalog, attach_redmapper_member_match


class RMIntermediaryTests(unittest.TestCase):
    def test_redshift_hierarchy_and_continuum_margin(self):
        z, source = adopted_rm_redshift([.2, -1, np.nan, .5], [.5, .25, .6, .2])
        np.testing.assert_allclose(z, [.2, .25, .6, .5])
        np.testing.assert_array_equal(source, ['SDSS_SPEC', 'RM_PHOTO', 'RM_PHOTO', 'SDSS_SPEC'])
        self.assertAlmostEqual(Z_MIN-.1*(1+Z_MIN), .05)
        self.assertAlmostEqual(Z_MAX+.1*(1+Z_MAX), .4)

    def test_release_keys_photoz_fallback_and_identity(self):
        clusters = Table(dict(MEM_MATCH_ID=[11,22], LAMBDA_CHISQ=[8.,12.],
            RA=[10.,20.], DEC=[0.,0.], BCG_SPEC_Z=[.2,-1.], Z_LAMBDA=[.21,.25],
            R_LAMBDA=[.5,.6], PHOTOID=[101,202], MODEL_MAG=np.ones((2,5))*20,
            MODEL_MAGERR=np.ones((2,5))*.1))
        members = Table(dict(MEM_MATCH_ID=[11,11,22], ID=[7,8,9], PHOTOID=[101,102,202],
            RA=[10.,10.01,20.], DEC=[0.,0.,0.], ZSPEC=[.2,.2,-1.], R=[0.,.1,0.],
            P=[1.,.5,1.], MODEL_MAG=np.ones((3,5))*20, MODEL_MAGERR=np.ones((3,5))*.1))
        bgs = Table(dict(RA_BGS=[10.,20.], DEC_BGS=[0.,0.], Z_BGS=[.2,.26]))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            clusters.write(p/'clusters.fits')
            members.write(p/'members.fits')
            with patch('make_catalogs.make_RM_cluster_member_combined.load_bgs_catalog',return_value=bgs):
                out=prepare(p/'clusters.fits',p/'members.fits',p/'unused',p/'out.pkl')
            self.assertEqual(len(out),3)
            self.assertEqual(set(out['ID']),{11,22})
            self.assertEqual(out['CENTER_SEARCH_SOURCE'][-1],'RM_PHOTO')
            self.assertAlmostEqual(out['Z_SPEC_central'][-1],.25)
            self.assertEqual(out['CENTER_SOURCE'][-1], 'RM_PHOTO')
            self.assertAlmostEqual(out['Z_BGS_CENTER'][-1], .26)
            c,m=load_redmapper_catalog(p/'out.pkl')
            self.assertEqual(len(m),3)  # Equal redshift does not remove a satellite.
            self.assertIn('RM_SELECTION_Z', c.colnames)
            self.assertIn('BGS_CENTER_DZ', c.colnames)
            pairs=Table(dict(ID=[11,11,22], RA_BGS=[10.,10.01,20.], DEC_BGS=[0.,0.,0.]))
            matched=attach_redmapper_member_match(pairs,m)
            np.testing.assert_array_equal(matched['IS_CENTRAL'],[True,False,True])


if __name__ == '__main__':
    unittest.main()
