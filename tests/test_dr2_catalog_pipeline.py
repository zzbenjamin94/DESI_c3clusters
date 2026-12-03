"""Synthetic unit tests for the DR2 BGS/redMaPPer catalog pipeline.

These tests do not require access to the NERSC DR2 catalogs. They exercise the
catalog loader, projected matching, geometric correction, luminosity-function
correction, and combined per-galaxy weights using small inputs with known
answers.
"""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.table import Table, MaskedColumn

from make_catalogs import projection_match_catalogs as pipeline
from tools.richness_selection import (
    make_redshift_offset_bins,
    make_z_bins,
    select_richness_analysis_sample,
)


class TestRedmapperCatalogLoading(unittest.TestCase):
    def test_parent_loader_retains_clusters_outside_analysis_redshift_range(self):
        source = Table()
        source["ID"] = [1, 2, 3, 4]
        source["LAMBDA"] = [30.0, 40.0, 50.0, 60.0]
        source["Z_LAMBDA"] = [0.09, 0.10, 0.399, 0.40]
        source["R_LAMBDA"] = [1.0, 1.0, 1.0, 1.0]
        source["Z_SPEC_central"] = [0.09, 0.10, 0.399, 0.40]
        source["RA_central"] = [10.0, 20.0, 30.0, 40.0]
        source["DEC_central"] = [0.0, 1.0, 2.0, 3.0]
        source["MODEL_MAG_R_central"] = [17.0, 17.0, 17.0, 17.0]
        source["MODEL_MAGERR_R_central"] = [0.01, 0.01, 0.01, 0.01]
        source["Z_SPEC_member"] = [0.091, 0.101, 0.398, 0.401]
        source["RA_member"] = [10.01, 20.01, 30.01, 40.01]
        source["DEC_member"] = [0.01, 1.01, 2.01, 3.01]
        source["R_member"] = [0.1, 0.1, 0.1, 0.1]
        source["P_member"] = [0.9, 0.9, 0.9, 0.9]
        source["MODEL_MAG_R_member"] = [18.0, 18.0, 18.0, 18.0]
        source["MODEL_MAGERR_R_member"] = [0.02, 0.02, 0.02, 0.02]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "RM_SDSS_df.pkl"
            with path.open("wb") as handle:
                pickle.dump(source, handle)
            clusters, members = pipeline.load_redmapper_catalog(path)

        self.assertEqual(list(clusters["ID"]), [1, 2, 3, 4])
        self.assertEqual(list(members["ID"]), [1, 2, 3, 4])


class TestRichnessPostprocessingSelection(unittest.TestCase):
    def test_science_cuts_are_applied_only_in_postprocessing(self):
        table = Table()
        table["ID"] = np.arange(1, 9)
        table["Z_SPEC_central"] = [
            0.09,
            0.10,
            0.20,
            0.349,
            0.35,
            0.20,
            0.20,
            0.20,
        ]
        table["Z_BGS"] = [
            0.09,
            0.05,
            0.20,
            0.399,
            0.35,
            0.40,
            0.27,
            0.145,
        ]

        selected = select_richness_analysis_sample(table)

        self.assertEqual(list(selected["ID"]), [2, 3, 4, 8])
        self.assertIn("DZ_CLUSTER", selected.colnames)
        self.assertTrue(np.all(np.abs(selected["DZ_CLUSTER"]) <= 0.05))

    def test_shared_redshift_bins_have_the_requested_three_intervals(self):
        self.assertEqual(
            make_z_bins(),
            [[0.10, 0.18], [0.18, 0.24], [0.24, 0.35]],
        )

    def test_offset_bins_span_exactly_minus_to_plus_point_zero_five(self):
        bins = make_redshift_offset_bins()
        self.assertAlmostEqual(float(bins.bin_boundaries[0]), -0.05)
        self.assertAlmostEqual(float(bins.bin_boundaries[-1]), 0.05)
        self.assertTrue(np.all(np.diff(bins.bin_boundaries) > 0))


class TestDR2CatalogLoading(unittest.TestCase):
    def test_gravity_full_catalog_and_validator_accept_z_not4clus(self):
        from make_catalogs.validate_dr2_catalogs import ValidationReport, validate_bgs_file
        source = Table({'TARGETID': [1], 'RA': [10.], 'DEC': [0.],
                        'Z_not4clus': [.2], 'PROB_OBS': [.5], 'FLUX_R': [10.]})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'BGS_BRIGHT_full.dat.fits'
            source.write(path)
            loaded = pipeline.load_bgs_catalog(Path(tmpdir))
            report = ValidationReport()
            validate_bgs_file(path, 10, False, report)
        np.testing.assert_allclose(loaded['Z_BGS'], [.2])
        np.testing.assert_allclose(loaded['COMP_WEIGHT'], [2.])
        self.assertEqual(report.failures, [])

    def test_load_bgs_catalog_standardizes_columns_and_computes_weight(self):
        source = Table()
        source["TARGETID"] = [101, 102, 103, 104, 105]
        source["RA"] = [10.0, 10.1, 10.2, 10.3, 10.4]
        source["DEC"] = [-1.0, -0.9, -0.8, -0.7, -0.6]
        source["Z"] = [0.10, 0.20, 0.30, 0.40, 0.50]
        source["PROB_OBS"] = [1.0, 0.5, 0.25, 0.0, np.nan]
        source["FLUX_R"] = [10.0, 20.0, 30.0, 40.0, 50.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "BGS_BRIGHT_full_noveto.dat.fits"
            source.write(path)
            loaded = pipeline.load_bgs_catalog(path)

        self.assertIn("RA_BGS", loaded.colnames)
        self.assertIn("DEC_BGS", loaded.colnames)
        self.assertIn("Z_BGS", loaded.colnames)
        self.assertIn("COMP_WEIGHT", loaded.colnames)
        np.testing.assert_allclose(
            loaded["COMP_WEIGHT"],
            [1.0, 2.0, 4.0],
        )
        np.testing.assert_array_equal(loaded["TARGETID"], [101, 102, 103])

    def test_invalid_probabilities_removed_before_matching(self):
        source = Table({
            "TARGETID": np.arange(9), "RA": np.full(9, 10.0),
            "DEC": np.zeros(9), "Z": np.linspace(0.04, 0.42, 9),
        })
        source["PROB_OBS"] = MaskedColumn(
            [1.0, 0.0, -1.0, np.nan, np.inf, -np.inf, 1.1, 0.5, 0.25],
            mask=[False] * 7 + [True, False],
        )
        path = Path("BGS_BRIGHT_full_noveto.dat.fits")
        with patch.object(pipeline, "discover_files", return_value=[path]), patch.object(
            pipeline.Table, "read", return_value=source
        ):
            loaded = pipeline.load_bgs_catalog(path)
        np.testing.assert_array_equal(loaded["TARGETID"], [0, 8])
        np.testing.assert_allclose(loaded["COMP_WEIGHT"], [1.0, 4.0])
        np.testing.assert_allclose(loaded["Z_BGS"], [0.04, 0.42])
        self.assertEqual(len(source), 9)

    def test_no_valid_probabilities_fails_before_matching(self):
        source = Table({"TARGETID": [1], "RA": [10.0], "DEC": [0.0],
                        "Z": [0.2], "PROB_OBS": [0.0]})
        path = Path("BGS_BRIGHT_full_noveto.dat.fits")
        with patch.object(pipeline, "discover_files", return_value=[path]), patch.object(
            pipeline.Table, "read", return_value=source
        ):
            with self.assertRaisesRegex(ValueError, "No BGS rows"):
                pipeline.load_bgs_catalog(path)

    def test_load_bgs_catalog_requires_prob_obs(self):
        source = Table()
        source["TARGETID"] = [101]
        source["RA"] = [10.0]
        source["DEC"] = [-1.0]
        source["Z"] = [0.2]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "BGS_BRIGHT_full_noveto.dat.fits"
            source.write(path)
            with self.assertRaisesRegex(KeyError, "PROB_OBS"):
                pipeline.load_bgs_catalog(path)


class TestDR2Weights(unittest.TestCase):
    def test_combined_weight_has_known_answer(self):
        table = Table()
        table["COMP_WEIGHT"] = [1.0, 2.0]
        table["GEOMETRIC_FRACTION"] = [0.5, 0.5]
        table["LF_WEIGHT"] = [3.0, 3.0]

        weighted = pipeline.add_weight_columns(table)

        np.testing.assert_allclose(weighted["GEOMETRIC_WEIGHT"], [2.0, 2.0])
        np.testing.assert_allclose(weighted["TOTAL_WEIGHT"], [6.0, 12.0])
        np.testing.assert_allclose(
            weighted["TOTAL_WEIGHT"],
            weighted["COMP_WEIGHT"]
            * weighted["GEOMETRIC_WEIGHT"]
            * weighted["LF_WEIGHT"],
        )

    def test_invalid_geometric_fraction_does_not_create_infinite_weight(self):
        table = Table()
        table["COMP_WEIGHT"] = [1.0, 1.0, 1.0]
        table["GEOMETRIC_FRACTION"] = [0.0, np.nan, 1.0]
        table["LF_WEIGHT"] = [1.0, 1.0, 1.0]

        weighted = pipeline.add_weight_columns(table)

        np.testing.assert_allclose(weighted["GEOMETRIC_WEIGHT"], [0.0, 0.0, 1.0])
        np.testing.assert_allclose(weighted["TOTAL_WEIGHT"], [0.0, 0.0, 1.0])
        self.assertTrue(np.all(np.isfinite(weighted["TOTAL_WEIGHT"])))

    def test_lf_weight_is_cluster_level_and_increases_with_redshift(self):
        table = Table()
        table["ID"] = [1, 1, 2, 2]
        table["Z_SPEC_central"] = [0.1, 0.1, 0.35, 0.35]
        table["COMP_WEIGHT"] = [1.0, 2.0, 1.0, 2.0]
        table["GEOMETRIC_FRACTION"] = [1.0, 1.0, 1.0, 1.0]

        summary = pd.DataFrame(
            {
                "log10_L_star": [10.5],
                "alpha": [-0.8],
                "M_star_minus_5logh": [-20.5],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            summary_path = Path(tmpdir) / "lf_summary.csv"
            summary.to_csv(summary_path, index=False)
            weighted = pipeline.add_lf_weight_columns(table, summary_path)

        for group in weighted.group_by("ID").groups:
            np.testing.assert_allclose(group["LF_WEIGHT"], group["LF_WEIGHT"][0])

        cluster_weights = {
            int(group["ID"][0]): float(group["LF_WEIGHT"][0])
            for group in weighted.group_by("ID").groups
        }
        # The RM-adjusted 0.2 L* reference is brighter than the z=0.1 limit.
        # Do not restore the obsolete floor of one at low redshift.
        self.assertGreater(cluster_weights[1], 0.0)
        self.assertLess(cluster_weights[1], 1.0)
        self.assertGreater(cluster_weights[2], cluster_weights[1])


class TestProjectedMatching(unittest.TestCase):
    def test_projected_and_redshift_cuts_and_pair_uniqueness(self):
        clusters = Table()
        clusters["ID"] = [11]
        clusters["RA_central"] = [150.0]
        clusters["DEC_central"] = [2.0]
        clusters["Z_SPEC_central"] = [0.2]
        clusters["LAMBDA"] = [40.0]
        clusters['R_LAMBDA'] = [.8]

        bgs = Table()
        bgs["TARGETID"] = [1, 2, 3, 1]
        bgs["RA_BGS"] = [150.0, 151.0, 150.0, 150.0]
        bgs["DEC_BGS"] = [2.0, 2.0, 2.0, 2.0]
        bgs["Z_BGS"] = [0.2, 0.2, 0.8, 0.2]
        bgs["PROB_OBS"] = [1.0, 1.0, 1.0, 1.0]
        bgs["COMP_WEIGHT"] = [1.0, 1.0, 1.0, 1.0]

        matched = pipeline.match_bgs_to_clusters_projected(clusters, bgs)

        self.assertEqual(len(matched), 1)
        self.assertEqual(int(matched["TARGETID"][0]), 1)
        self.assertTrue(bool(matched["central_flag"][0]))
        self.assertLess(float(matched["R_PROJ_HMPC"][0]), pipeline.PROJECTED_APERTURE_HMPC)
        self.assertLessEqual(abs(float(matched["DZ_CLUSTER"][0])), pipeline.DZ_ABS_MAX)


class TestGeometricCoverage(unittest.TestCase):
    def test_rm_radius_uses_angular_diameter_distance(self):
        clusters = Table({'R_LAMBDA': [.5, 1.], 'Z_SPEC_central': [.2, .3]})
        radius = pipeline.rm_aperture_comoving_hmpc(clusters)
        np.testing.assert_allclose(radius, [.6, 1.3])
        theta = pipeline.angular_radius_deg_from_hmpc(radius, clusters['Z_SPEC_central'])
        expected = np.rad2deg(clusters['R_LAMBDA'] /
                             (pipeline.COSMO.angular_diameter_distance([.2, .3]).value * pipeline.H))
        np.testing.assert_allclose(theta, expected)
        clusters['R_LAMBDA'][0] = np.nan
        with self.assertRaises(ValueError):
            pipeline.rm_aperture_comoving_hmpc(clusters)

    def test_coverage_threshold_inclusive_and_nonfinite_rejected(self):
        table = Table({'GEOMETRIC_FRACTION': [.79, .8, 1.1, np.nan, np.inf, 0.]})
        np.testing.assert_array_equal(pipeline.geometric_coverage_mask(table),
                                      [False, True, True, False, False, False])

    def test_matching_uses_per_cluster_radius(self):
        clusters = Table({'ID': [1, 2], 'RA_central': [0., 0.], 'DEC_central': [0., 0.],
                          'Z_SPEC_central': [.2, .2], 'R_LAMBDA': [.5, 1.]})
        angle = pipeline.angular_radius_deg_from_hmpc(.75*1.2, .2)
        bgs = Table({'TARGETID': [100], 'RA_BGS': [angle], 'DEC_BGS': [0.], 'Z_BGS': [.2]})
        result = pipeline.match_bgs_to_clusters_projected(clusters, bgs)
        np.testing.assert_array_equal(result['ID'], [2])
        np.testing.assert_allclose(result['RM_APERTURE_HMPC'], [1.])
        np.testing.assert_allclose(result['APERTURE_COMOVING_HMPC'], [1.2])
        np.testing.assert_allclose(result['R_PROJ_HMPC'], [.9])

    def test_gravity_random_discovery_and_four_file_normalization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            for i in range(5):
                (directory / f'BGS_BRIGHT_{i}_full.ran.fits').touch()
            (directory / 'BGS_BRIGHT_full.dat.fits').touch()
            files = pipeline.discover_random_files(directory)
        self.assertEqual([f.name for f in files],
                         [f'BGS_BRIGHT_{i}_full.ran.fits' for i in range(4)])
        clusters = Table({'ID': [1], 'RA_central': [10.], 'DEC_central': [0.],
                          'Z_SPEC_central': [.2], 'R_LAMBDA': [.8]})
        theta = pipeline.angular_radius_deg_from_hmpc(
            pipeline.rm_aperture_comoving_hmpc(clusters), clusters['Z_SPEC_central'])
        counts = .8 * np.pi * theta**2 * pipeline.RANDOM_DENSITY_PER_DEG2 * len(files)
        geo = pipeline.build_geo_table(clusters, counts, len(files))
        np.testing.assert_allclose(geo['GEOMETRIC_FRACTION'], [.8])
        np.testing.assert_array_equal(geo['N_random_files_GEOMETRIC_FRACTION'], [4])

    def test_geo_fraction_has_known_answer(self):
        clusters = Table()
        clusters["ID"] = [1, 2]
        clusters["RA_central"] = [10.0, 20.0]
        clusters["DEC_central"] = [0.0, 1.0]
        clusters["Z_SPEC_central"] = [0.2, 0.3]
        clusters['R_LAMBDA'] = [.5, 1.]

        theta = pipeline.angular_radius_deg_from_hmpc(
            pipeline.rm_aperture_comoving_hmpc(clusters),
            clusters["Z_SPEC_central"],
        )
        expected_per_file = np.pi * theta**2 * pipeline.RANDOM_DENSITY_PER_DEG2
        n_files = 2
        desired_fraction = np.array([1.0, 0.5])
        counts = desired_fraction * expected_per_file * n_files

        geo = pipeline.build_geo_table(clusters, counts, n_files)

        np.testing.assert_allclose(geo["GEOMETRIC_FRACTION"], desired_fraction)

    def test_rank_file_assignment_is_complete_and_disjoint(self):
        files = [Path(f"random-{i}.fits") for i in range(11)]
        assignments = [pipeline.assigned_random_files(files, rank, 4) for rank in range(4)]
        flattened = [path for assignment in assignments for path in assignment]

        self.assertCountEqual(flattened, files)
        self.assertEqual(len(flattened), len(set(flattened)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
