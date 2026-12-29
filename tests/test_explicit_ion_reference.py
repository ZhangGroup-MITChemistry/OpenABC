"""Small, local reference comparisons for the optional explicit-ion tools."""

import unittest

import numpy as np

from openabc.forcefields.explicit_ion_analysis import ExplicitIonEnergy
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
        for cutoff in (2.0, 2.5):
            system = make_system(IONS, pme_cutoff=cutoff * NM, pme_ewald_tolerance=1e-6,
                                 dielectric_cutoff=1.2 * NM)
            context = mm.Context(system, mm.VerletIntegrator(0.001),
                                 mm.Platform.getPlatformByName('Reference'))
            pme = system.getForce(1)
            self.assertEqual(pme.getEwaldErrorTolerance(), 1e-6)
            self.assertEqual(pme.getCutoffDistance(), cutoff * NM)
            self.assertTrue(all(n > 0 for n in pme.getPMEParametersInContext(context)[1:]))
            results.append(evaluate(context, [[0, 0, 0], [0.43, 0.11, 0.28]], {12}))
            del context
        for a, b in zip(*results):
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
        parts = analysis.evaluate(xyz)
        self.assertAlmostEqual(parts['pme'], evaluate(context, xyz, {6, 7})[0])
        self.assertAlmostEqual(parts['elec_corr'], -138.935457644 * (1/41.6 - 1/78) / 0.39)
        lj = lambda r: 4 * 0.35091208 * ((0.31352 / r)**12 - (0.31352 / r)**6)
        self.assertAlmostEqual(parts['lj'], lj(0.39) - lj(1.2))
        self.assertGreater(parts['hydration'], 0)
        self.assertAlmostEqual(parts['lj_hydration'] + parts['elec_corr'],
                               evaluate(context, xyz, {3})[0])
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
