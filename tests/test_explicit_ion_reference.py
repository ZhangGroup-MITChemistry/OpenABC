"""Small, local reference comparisons for the optional explicit-ion tools."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from openabc.forcefields.explicit_ion_analysis import ExplicitIonEnergy
from openabc.forcefields import SMOG3SPN2ExplicitIonModel
from openabc.forcefields.parsers import SMOGParser
from openabc.forcefields.functional_terms import native_pair_gaussian_term
from openabc.utils import parse_pdb, write_pdb
from openabc.utils.lammps import read_lammps_dump, read_lammps_native_pairs
import test_explicit_ion
from test_explicit_ion import make_system, mm, unit


IONS = [('NA', 'NA'), ('CL', 'CL')]
KJ = unit.kilojoule_per_mole
NM = unit.nanometer


def evaluate(context, positions, groups=-1):
    context.setPositions(positions)
    state = context.getState(getEnergy=True, getForces=True, groups=groups)
    return (state.getPotentialEnergy().value_in_unit(KJ),
            state.getForces(asNumpy=True).value_in_unit(KJ / NM))


class TestPME(unittest.TestCase):
    def test_independent_options(self):
        default = make_system(IONS)
        sr, pme = default.getForces()
        for opts in [dict(pme_cutoff=20 * unit.angstrom), dict(pme_ewald_tolerance=1e-6)]:
            system = make_system(IONS, **opts)
            other_sr, other_pme = system.getForces()
            self.assertEqual(mm.XmlSerializer.serialize(sr), mm.XmlSerializer.serialize(other_sr))
            self.assertEqual(other_pme.getCutoffDistance(),
                             opts.get('pme_cutoff', pme.getCutoffDistance()))
            self.assertEqual(other_pme.getEwaldErrorTolerance(),
                             opts.get('pme_ewald_tolerance', pme.getEwaldErrorTolerance()))

    def test_invalid_options(self):
        for value in (0, -1, 0.5, np.inf, np.nan, True, '1e-6', 0.1 * NM):
            with self.subTest(tolerance=value), self.assertRaises((TypeError, ValueError)):
                make_system(IONS, pme_ewald_tolerance=value)
        for value in (0 * NM, -1 * NM, 3.01 * NM, np.nan * NM, np.inf * NM,
                      1, 2 * unit.picosecond, [1, 2] * NM):
            with self.subTest(cutoff=value), self.assertRaises((TypeError, ValueError)):
                make_system(IONS, pme_cutoff=value)

    def test_pme_cutoff_convergence(self):
        results = []
        for name, cutoff in [('Reference', 2.0), ('Reference', 2.5), ('CPU', 2.0), ('CPU', 2.5)]:
            system = make_system(IONS, pme_cutoff=cutoff * NM, pme_ewald_tolerance=1e-6,
                                 dielectric_cutoff=1.2 * NM)
            context = mm.Context(system, mm.VerletIntegrator(0.001),
                                 mm.Platform.getPlatformByName(name),
                                 {'Threads': '1'} if name == 'CPU' else {})
            pme = system.getForce(1)
            self.assertEqual(pme.getEwaldErrorTolerance(), 1e-6)
            self.assertEqual(pme.getCutoffDistance(), cutoff * NM)
            self.assertTrue(all(n > 0 for n in pme.getPMEParametersInContext(context)[1:]))
            results.append(evaluate(context, [[0, 0, 0], [0.43, 0.11, 0.28]], {12}))
            del context
        for result in results[1:]:
            for a, b in zip(results[0], result):
                np.testing.assert_allclose(a, b, atol=2e-5, rtol=0)


class TestEnergyReporting(unittest.TestCase):
    def test_components_and_unchanged_system(self):
        system = make_system(IONS, force_group_sr=3, force_group_PME=6,
                             dielectric_cutoff=0.5 * NM, pme_cutoff=2 * NM)
        system.getForce(1).setReciprocalSpaceForceGroup(7)
        xml = mm.XmlSerializer.serialize(system)
        context = mm.Context(system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName('Reference'))
        xyz = [[0, 0, 0], [0.39, 0, 0]]
        before = evaluate(context, xyz)
        analysis = ExplicitIonEnergy(system)
        settings = analysis.pme_settings()
        self.assertEqual(settings['cutoff_nm'], 2.0)
        self.assertEqual(settings['ewald_tolerance'], system.getForce(1).getEwaldErrorTolerance())
        self.assertGreater(settings['alpha_per_nm'], 0)
        self.assertTrue(all(n > 0 for n in settings['grid']))
        parts = analysis.evaluate(xyz)
        self.assertAlmostEqual(parts['pme'], evaluate(context, xyz, {6, 7})[0])
        self.assertAlmostEqual(parts['elec_corr'], -138.935457644 * (1/41.6 - 1/78) / 0.39)

        def lj(r):
            return 4 * 0.35091208 * ((0.31352 / r)**12 - (0.31352 / r)**6)

        self.assertAlmostEqual(parts['lj'], lj(0.39) - lj(1.2))
        self.assertGreater(parts['hydration'], 0)
        self.assertAlmostEqual(parts['raw_short_range'], evaluate(context, xyz, {3})[0])
        self.assertAlmostEqual(parts['lj_hydration'], parts['raw_short_range'] - parts['elec_corr'])
        self.assertAlmostEqual(parts['nonbonded_total'], before[0])
        # Reuse the evaluator across frames and restore the default box.
        far = analysis.evaluate([[0, 0, 0], [0.6, 0, 0]], np.diag([7.0] * 3))
        self.assertEqual(far['elec_corr'], 0)
        self.assertEqual(far['full_electrostatics'], far['pme'])
        self.assertAlmostEqual(analysis.evaluate(xyz)['nonbonded_total'], before[0])
        self.assertEqual(mm.XmlSerializer.serialize(system), xml)
        for a, b in zip(before, evaluate(context, xyz)):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)

    def test_missing_or_ambiguous_forces(self):
        with self.assertRaises(ValueError):
            ExplicitIonEnergy(mm.System())
        system = make_system(IONS)
        extra = mm.NonbondedForce()
        extra.setNonbondedMethod(mm.NonbondedForce.PME)
        system.addForce(extra)
        with self.assertRaises(ValueError):
            ExplicitIonEnergy(system)


class TestReferenceFrames(unittest.TestCase):
    frame = """ITEM: TIMESTEP
12
ITEM: NUMBER OF ATOMS
3
ITEM: BOX BOUNDS pp pp pp
-30 30
0 70
0 80
ITEM: ATOMS type z id x y
1 12 42 -27.123456789123 5
2 14 99 2 7
1 12 10 29 5
"""

    def read(self, text, ids=(10, 42, 99), bonds=()):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frames.dump'
            path.write_text(text)
            return list(read_lammps_dump(path, ids, bonds))

    def test_order_precision_and_whole_solutes(self):
        second = (self.frame.replace('0 70', '0 90').replace('z id x y', 'zu id xu yu')
                  .replace('12\nITEM', '13\nITEM').replace('-27.123456789123', '32.876543210877'))
        raw = self.read(self.frame)[0][1]
        self.assertEqual(raw.dtype, np.float64)
        self.assertEqual(raw[1, 0], -27.123456789123 / 10)
        first, last = self.read(self.frame + second, bonds=[(1, 0)])
        self.assertEqual((first[0], last[0]), (12, 13))
        np.testing.assert_array_equal(first[2], np.diag([6, 7, 8]))
        np.testing.assert_array_equal(last[2], np.diag([6, 9, 8]))
        raw[1, 0] += 6
        for _, xyz, _ in (first, last):
            np.testing.assert_allclose(xyz, raw, atol=1e-14, rtol=0)

    def test_invalid_frames(self):
        for ids in [(10, 42, 42), (0, 42, 99), (10, 42), (10, 42, 98)]:
            with self.assertRaises(ValueError):
                self.read(self.frame, ids)
        for field, bad in [('99', '42'), ('29', 'nan'), ('x ', 'xs '), ('pp pp pp', 'xy xz yz pp pp pp'),
                           ('0 70', '0 0'), ('29 5', '')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.read(self.frame.replace(field, bad))
        with self.assertRaises(ValueError):
            self.read(self.frame, bonds=[(0, 3)])
        with self.assertRaisesRegex(ValueError, 'cycle'):
            self.read(self.frame, bonds=[(0, 1), (1, 2), (2, 0)])

    def test_charged_exception_and_periodic_bond(self):
        system = make_system([('CA', 'ARG'), ('CA', 'ASP')] + IONS)
        sr, pme = system.getForces()
        sr.addExclusion(0, 1)
        pme.addException(0, 1, 0, 0, 0)
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, 0.38, 100)
        bond.setUsesPeriodicBoundaryConditions(True)
        system.addForce(bond)
        context = mm.Context(system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName('Reference'))
        xyz = np.array([[0.1, 0, 0], [0.5, 0, 0], [0.2, 0.5, 0], [0.8, 0.5, 0]])
        translated = xyz.copy()
        translated[:2] += [6, -6, 0]
        for group in (0, 11, 12):
            before = evaluate(context, xyz, {group})
            after = evaluate(context, translated, {group})
            for a, b in zip(before, after):
                np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)

    def test_1apl_dna_periodic_geometry(self):
        _, positions, dna = test_explicit_ion.ExplicitIonTests.load_1apl_frame()
        model = SMOG3SPN2ExplicitIonModel()
        model.append_mol(dna)
        model.create_system(top=None, box_a=20, box_b=20, box_c=20, remove_cmmotion=False)
        model.add_dna_base_pairs()
        model.add_dna_cross_stackings()
        context = mm.Context(model.system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName('Reference'))
        xyz = positions[59:183].astype(np.float64)
        translated = xyz.copy()
        translated[:62] += [20, 0, -20]
        for group in (9, 10):
            before = evaluate(context, xyz, {group})
            after = evaluate(context, translated, {group})
            self.assertGreater(abs(before[0]), 1)
            for a, b in zip(before, after):
                np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)


class TestNativePairs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'ca_pair_list.txt'

    def make_parser(self):
        pdb = parse_pdb(str(test_explicit_ion.FIXTURE / '1apl.pdb'))
        protein = str(self.path.with_name('protein.pdb'))
        write_pdb(pdb.loc[pdb.chainID == 'C'].reset_index(drop=True), protein)
        return SMOGParser.from_atomistic_pdb(protein, str(self.path.with_name('ca.pdb')),
                                             default_parse=False)

    def test_skip_native_search_preserves_manual_contacts(self):
        parser = self.make_parser()
        parser.parse_mol(False)  # Legacy positional call on a fresh parser.
        self.assertFalse(hasattr(parser, 'native_pairs'))
        bonded = parser.protein_exclusions.copy()
        contacts = pd.DataFrame([[1, 44, 3.0, 1.2, 0.05, 2e-5]],
                                columns=['a1', 'a2', 'epsilon_G', 'mu', 'sigma_G', 'alpha_G'])
        parser.native_pairs = contacts.copy()
        parser.parse_mol(False)
        pd.testing.assert_frame_equal(parser.native_pairs, contacts)
        self.assertIn((1, 44), set(map(tuple, parser.protein_exclusions.values)))
        parser.parse_mol(get_native_pairs=False, exclude_native_pairs=False)
        pd.testing.assert_frame_equal(parser.native_pairs, contacts)
        pd.testing.assert_frame_equal(parser.protein_exclusions, bonded)

    def test_skip_native_search_preserves_shadow_contacts(self):
        parser = self.make_parser()
        parser.parse_mol()
        contacts = parser.native_pairs.copy()
        exclusions = parser.protein_exclusions.copy()
        self.assertFalse(contacts.empty)
        parser.parse_mol(get_native_pairs=False, bonded_energy_scale=7)
        pd.testing.assert_frame_equal(parser.native_pairs, contacts)
        pd.testing.assert_frame_equal(parser.protein_exclusions, exclusions)

    def test_import_and_exclusions(self):
        parser = self.make_parser()
        self.path.write_text('# two different contacts\n45 2 ca 0.8962725 11.99987225 0.5 16777216 14.99987225\n'
                             '6 11 ca 0.5 6.4 0.4 10000000 8.8 # second\n')
        parser.parse_mol(native_pair_file=self.path, bonded_energy_scale=7)
        contacts = parser.native_pairs.copy()
        np.testing.assert_array_equal(contacts[['a1', 'a2']], [[1, 44], [5, 10]])
        np.testing.assert_allclose(contacts[['epsilon_G', 'mu', 'sigma_G', 'alpha_G']],
                                   [[0.8962725 * 4.184, 1.199987225, 0.05, 0.8962725 * 4.184 * 1.6777216e-5],
                                    [2.092, 0.64, 0.04, 2.092e-5]], rtol=1e-12, atol=0)
        self.assertEqual(parser.protein_bonds.k_bond.iloc[0], 140000)
        self.assertIn((1, 44), set(map(tuple, parser.protein_exclusions.values)))
        parser.parse_mol(get_native_pairs=False)
        pd.testing.assert_frame_equal(parser.native_pairs, contacts)
        self.assertIn((1, 44), set(map(tuple, parser.protein_exclusions.values)))
        self.assertIn((1, 2), set(map(tuple, parser.protein_exclusions.values)))
        parser.parse_mol(native_pair_file=self.path, native_atom_ids=range(59, 0, -1),
                         exclude_native_pairs=False)
        np.testing.assert_array_equal(parser.native_pairs[['a1', 'a2']], [[14, 57], [48, 53]])
        self.assertNotIn((14, 57), set(map(tuple, parser.protein_exclusions.values)))
        for options in [dict(native_pair_file=self.path, get_native_pairs=False),
                        dict(native_pair_file=self.path, native_atom_ids=[1, 2]),
                        dict(native_atom_ids=range(1, 60))]:
            with self.assertRaises(ValueError):
                parser.parse_mol(**options)

    def test_shifted_energy_force_and_periodicity(self):
        # Evaluate USER-SMOG in Angstrom and kcal/mol independently of OpenABC.
        self.path.write_text('82 31 ca 0.6 6 0.5 10000000 9\n')
        contacts = read_lammps_native_pairs(self.path, [31, 82])
        system = mm.System()
        system.addParticle(1)
        system.addParticle(1)
        system.setDefaultPeriodicBoxVectors(*np.diag([4.0] * 3))
        system.addForce(native_pair_gaussian_term(contacts, use_pbc=True))
        context = mm.Context(system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName('Reference'))

        def potential(r):
            g = np.exp(-0.5 * ((r - 6) / 0.5)**2)
            return 0.6 * ((1 - g) * 1e7 / r**12 - g)

        def shifted(nm):
            return 4.184 * (potential(min(nm * 10, 9)) - potential(9))

        for r in [0.36, 0.53, 0.6, 0.71, 0.89, 0.91]:
            h = 1e-6
            expected = (shifted(r - h) - shifted(r + h)) / (2 * h)
            for image in (0, -4):
                energy, force = evaluate(context, [[0, 0, 0], [image + r, 0, 0]])
                self.assertAlmostEqual(energy, shifted(r), delta=1e-10)
                np.testing.assert_allclose(force[:, 0], [-expected, expected], atol=1e-6, rtol=1e-9)

    def test_invalid_lists(self):
        row = '1 2 ca 0.5 6 0.5 1e7 9'
        for bad in ['', row + '\n2 1 ca 0.5 6 0.5 1e7 9', row.replace('1 2', '2 2'),
                    row.replace('1 2', '1 3'), row.replace('ca', 'morse'), row[:-2],
                    row[:-1] + '8', row.replace('1e7', '-1'), row.replace('1e7', 'nan'),
                    row.replace('0.5', '0'), row.replace('0.5', 'inf')]:
            self.path.write_text(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_lammps_native_pairs(self.path, [1, 2])
