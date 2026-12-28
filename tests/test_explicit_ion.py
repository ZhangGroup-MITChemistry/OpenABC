"""Regression tests for the SMOG + 3SPN2 explicit-ion nonbonded terms."""

import csv
import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
try:
    import openmm as mm
    from openmm import unit
except ImportError:
    import simtk.openmm as mm
    from simtk import unit

from openabc.forcefields import SMOG3SPN2ExplicitIonModel


TESTS = Path(__file__).resolve().parent
PARAMETERS = TESTS.parent / 'openabc' / 'forcefields' / 'parameters'


def make_system(atoms):
    model = SMOG3SPN2ExplicitIonModel()
    model.atoms = pd.DataFrame(atoms, columns=['name', 'resname'])
    model.exclusions = pd.DataFrame(columns=['a1', 'a2'])
    model.use_pbc = True
    model.system = mm.System()
    model.system.setDefaultPeriodicBoxVectors(*np.diag([6.0] * 3))
    for _ in atoms:
        model.system.addParticle(1.0)
    model.add_all_vdwl_elec()
    return model.system


class ExplicitIonTests(unittest.TestCase):
    def test_pme_charges_and_defaults(self):
        system = make_system([('CA', 'ARG'), ('CA', 'ASP'), ('CA', 'ALA'),
                              ('P', 'DA'), ('S', 'DA'), ('NA', 'NA'),
                              ('MG', 'MG'), ('CL', 'CL')])
        pme = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        defaults = mm.NonbondedForce()
        self.assertEqual(pme.getNonbondedMethod(), mm.NonbondedForce.PME)
        self.assertEqual(pme.getCutoffDistance(), defaults.getCutoffDistance())
        self.assertEqual(pme.getEwaldErrorTolerance(), defaults.getEwaldErrorTolerance())
        charges = [pme.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                   for i in range(pme.getNumParticles())]
        np.testing.assert_allclose(charges, np.array([1, -1, 0, -1, 0, 1, 2, -1]) / math.sqrt(78))

    def test_lammps_parameters(self):
        with (PARAMETERS / 'smog_3spn2_explicit_ion_parameters.csv').open() as f:
            rows = {(r['atom_type1'], r['atom_type2']): r for r in csv.DictReader(f)}
        # Atom types in the 1APL LAMMPS data file. The CSV groups ARG/LYS and ASP/GLU.
        types = {1: 'P', 16: 'AA+', 18: 'AA-', 20: 'AA-', 26: 'AA+',
                 35: 'NA', 36: 'MG', 37: 'CL'}
        checked = set()
        log = TESTS / 'check-explicit-ion' / 'lammps-output' / 'log.lammps.0'
        for line in log.read_text().splitlines():
            fields = line.split()
            if len(fields) < 7 or fields[0] != 'pair_coeff' or fields[3] not in ('gauss/cut', 'lj/cut'):
                continue
            if not all(s.isdigit() and int(s) in types for s in fields[1:3]):
                continue
            a, b = (types[int(s)] for s in fields[1:3])
            pair = (a, b) if (a, b) in rows else (b, a)
            if fields[3] == 'gauss/cut':
                # LAMMPS real units give H in kcal/mol * Angstrom and width in Angstrom.
                height, _, width = map(float, fields[5:8])
                column = 'gamma' + fields[4]
                expected = 4.184 * height / (width * math.sqrt(2 * math.pi))
                self.assertAlmostEqual(float(rows[pair][column]), expected, places=10)
            elif pair[1] in ('AA+', 'AA-') and pair[0] in ('NA', 'MG', 'CL'):
                column = 'cutoff_lj'
                self.assertAlmostEqual(float(rows[pair][column]), float(fields[6]) / 10, delta=5e-6)
            else:
                continue
            checked.add((pair, column))
        self.assertEqual(sum(column.startswith('gamma') for _, column in checked), 20)
        self.assertEqual(sum(column == 'cutoff_lj' for _, column in checked), 6)

    def test_na_asp_short_range_energy_and_force(self):
        # Independent Na-ASP potential from the LAMMPS coefficients, in kJ/mol and nm.
        def energy(r):
            x = (0.4065 / r)**6
            lj = 4 * 0.239 * 4.184 * (x - 0.5)**2 if x > 0.5 else 0.0
            hydration = 0.0
            for height, center, width in [(3.15488, 4.1, 0.57), (0.47801, 6.5, 0.4)]:
                gamma = height * 4.184 / (width * math.sqrt(2 * math.pi))
                hydration += gamma * (math.exp(-0.5 * ((10 * r - center) / width)**2)
                                      - math.exp(-0.5 * ((12 - center) / width)**2))
            dielectric = 41.6 + 36.4 * math.tanh((r - 0.344) / 0.125)
            return lj + hydration - 138.935458 * (1 / dielectric - 1 / 78) / r

        system = make_system([('NA', 'NA'), ('CA', 'ASP')])
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
        for r in (0.42, 0.50, 0.62):  # Sample both sides of the LJ cutoff and both hydration peaks.
            context.setPositions([[0, 0, 0], [r, 0, 0]])
            state = context.getState(getEnergy=True, getForces=True, groups={11})
            self.assertAlmostEqual(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                                   energy(r), delta=1e-6)
            h = 1e-6
            force = state.getForces()[1][0].value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            self.assertAlmostEqual(force, (energy(r - h) - energy(r + h)) / (2 * h), delta=1e-5)


if __name__ == '__main__':
    unittest.main()
