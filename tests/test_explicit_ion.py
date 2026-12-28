"""Regression tests for the SMOG + 3SPN2 explicit-ion nonbonded terms."""

import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mdtraj.formats import DCDTrajectoryFile
import numpy as np
import pandas as pd
try:
    import openmm as mm
    from openmm import unit
except ImportError:
    import simtk.openmm as mm
    from simtk import unit

from openabc.forcefields import SMOG3SPN2ExplicitIonModel
from openabc.forcefields.parsers import DNA3SPN2Parser, SMOGParser
from openabc.utils import parse_pdb, write_pdb


TESTS = Path(__file__).resolve().parent
PARAMETERS = TESTS.parent / 'openabc' / 'forcefields' / 'parameters'
FIXTURE = TESTS / 'check-explicit-ion'
LAMMPS = FIXTURE / 'lammps-output'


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
        log = LAMMPS / 'log.lammps.0'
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

    def test_ion_protein_short_range_energy_and_force(self):
        # LAMMPS coefficients for each ion with a charged amino acid.
        # Charge, sigma, r_D, zeta (nm), then two (H, center, width) sets in real units.
        ions = {
            'NA': (1, 0.4065, 0.344, 0.125, (3.15488, 4.1, 0.57), (0.47801, 6.5, 0.4)),
            'MG': (2, 0.3556, 0.375, 0.100, (1.29063, 6.1, 0.50), (0.97992, 8.3, 1.2)),
            'CL': (-1, 0.48725, 0.420, 0.050, (0.83652, 6.7, 1.5), (0.47801, 5.6, 0.4)),
        }
        for ion, params in ions.items():
            for residue, charge in [('ASP', -1), ('ARG', 1)]:
                with self.subTest(ion=ion, residue=residue):
                    self.check_pair(ion, residue, charge, *params)

    def check_pair(self, ion, residue, charge, ion_charge, sigma, r_d, zeta, first, second):
        product = ion_charge * charge
        peaks = [first, second] if product < 0 else [first]

        def energy(r):
            x = (sigma / r)**6
            lj = 4 * 0.239 * 4.184 * (x - 0.5)**2 if x > 0.5 else 0.0
            hydration = 0.0
            for height, center, width in peaks:
                gamma = height * 4.184 / (width * math.sqrt(2 * math.pi))
                hydration += gamma * (math.exp(-0.5 * ((10 * r - center) / width)**2)
                                      - math.exp(-0.5 * ((12 - center) / width)**2))
            dielectric = 41.6 + 36.4 * math.tanh((r - r_d) / zeta)
            return lj + hydration + product * 138.935458 * (1 / dielectric - 1 / 78) / r

        system = make_system([(ion, ion), ('CA', residue)])
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
        cutoff = 2**(1 / 6) * sigma
        # Sample both sides of the LJ cutoff and the slope of each hydration peak.
        distances = [cutoff - 0.025, cutoff + 0.025]
        distances.extend((center - width / 2) / 10 for _, center, width in peaks)
        for r in distances:
            context.setPositions([[0, 0, 0], [r, 0, 0]])
            state = context.getState(getEnergy=True, getForces=True, groups={11})
            self.assertAlmostEqual(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                                   energy(r), delta=1e-6)
            h = 1e-6
            force = state.getForces()[1][0].value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            self.assertAlmostEqual(force, (energy(r - h) - energy(r + h)) / (2 * h), delta=1e-5)

    def test_1apl_cpu_snapshot(self):
        """Evaluate one saved frame without integration, X3DNA or a LAMMPS executable."""
        lines = (LAMMPS / 'data.prot_dna_ions').read_text().splitlines()
        atoms = pd.read_csv(LAMMPS / 'data.prot_dna_ions', sep=r'\s+',
                            skiprows=lines.index('Atoms') + 1, nrows=215,
                            names='id chainID resSeq type charge x y z'.split())
        np.testing.assert_array_equal(atoms.id, np.arange(1, 216))
        with DCDTrajectoryFile(str(LAMMPS / 'DUMP_Extract_temp300.dcd')) as dcd:
            xyz, lengths, angles = dcd.read(n_frames=1)
        self.assertEqual(xyz.shape, (1, 215, 3))
        np.testing.assert_allclose(lengths[0], 200)
        np.testing.assert_allclose(angles[0], 90)
        positions = xyz[0] / 10  # DCD file coordinates are in Angstrom.

        model = SMOG3SPN2ExplicitIonModel()
        with TemporaryDirectory() as tmp:
            pdb = parse_pdb(str(FIXTURE / '1apl.pdb'))
            protein = str(Path(tmp) / 'protein.pdb')
            write_pdb(pdb.loc[pdb.chainID == 'C'].reset_index(drop=True), protein)
            model.append_mol(SMOGParser.from_atomistic_pdb(protein, str(Path(tmp) / 'ca.pdb')))
        # The second strand in the PDB differs from the LAMMPS system. Read
        # the latter's P/S/base order, including its two terminal base type sets.
        dna = DNA3SPN2Parser()
        dna.atoms = atoms.iloc[59:183].reset_index(drop=True)
        dna.atoms['name'] = dna.atoms.type.map(dict(enumerate('PSATGCATGCATGC', start=1)))
        bases = dna.atoms.name.where(dna.atoms.name.isin(list('ATGC')))
        dna.atoms['resname'] = 'D' + bases.bfill()
        dna.parse_mol(temp_from_x3dna=False)
        model.append_mol(dna)
        model.append_ions('NA', 32, coord=positions[183:])
        model.create_system(top=None, box_a=20, box_b=20, box_c=20, remove_cmmotion=False)
        model.parse_all_exclusions()
        model.add_all_vdwl_elec()
        sr, pme = model.system.getForces()
        self.assertEqual(sr.getNumExclusions(), 990)
        self.assertEqual({tuple(sr.getExclusionParticles(i)) for i in range(sr.getNumExclusions())},
                         {tuple(pme.getExceptionParameters(i)[:2]) for i in range(pme.getNumExceptions())})
        charges = [pme.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                   for i in range(pme.getNumParticles())]
        np.testing.assert_allclose(charges, atoms.charge / math.sqrt(78))

        context = mm.Context(model.system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName('CPU'), {'Threads': '2'})
        context.setPositions(positions)

        def evaluate(group):
            state = context.getState(getEnergy=True, getForces=True, groups={group})
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            self.assertTrue(np.isfinite(energy) and np.isfinite(forces).all())
            return energy, forces

        # OpenMM regression value for this frame, independent of the PME tolerance.
        self.assertAlmostEqual(evaluate(11)[0], 7.41872, delta=0.002)
        energy, forces = evaluate(12)
        # A second evaluation with the original physical charges checks the
        # dielectric scaling of both direct and reciprocal PME contributions.
        for i, charge in enumerate(atoms.charge):
            pme.setParticleParameters(i, charge, 0, 0)
        pme.updateParametersInContext(context)
        bare_energy, bare_forces = evaluate(12)
        np.testing.assert_allclose(energy, bare_energy / 78, rtol=5e-5)
        np.testing.assert_allclose(forces, bare_forces / 78, rtol=5e-5, atol=2e-5)


if __name__ == '__main__':
    unittest.main()
