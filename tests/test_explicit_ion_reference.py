"""Small, local reference comparisons for the optional explicit-ion tools."""

import unittest

import numpy as np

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
