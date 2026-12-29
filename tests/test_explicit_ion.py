"""Regression tests for the SMOG + 3SPN2 explicit-ion nonbonded terms."""

import csv
import math
import os
from pathlib import Path
import subprocess
import sys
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

from openabc.forcefields import SMOG3SPN2ExplicitIonModel, SMOG3SPN2Model
from openabc.forcefields.parsers import DNA3SPN2Parser, SMOGParser
from openabc.utils import parse_pdb, write_pdb


TESTS = Path(__file__).resolve().parent
PARAMETERS = TESTS.parent / 'openabc' / 'forcefields' / 'parameters'
FIXTURE = TESTS / 'check-explicit-ion'
LAMMPS = FIXTURE / 'lammps-output'
PARAMETER_CSV = 'smog_3spn2_explicit_ion_parameters.csv'


def make_system(atoms, **force_options):
    model = SMOG3SPN2ExplicitIonModel()
    model.atoms = pd.DataFrame(atoms, columns=['name', 'resname'])
    model.exclusions = pd.DataFrame(columns=['a1', 'a2'])
    model.use_pbc = True
    model.system = mm.System()
    model.system.setDefaultPeriodicBoxVectors(*np.diag([6.0] * 3))
    for _ in atoms:
        model.system.addParticle(1.0)
    model.add_all_vdwl_elec(**force_options)
    return model.system


class ExplicitIonTests(unittest.TestCase):
    def test_parameter_regeneration(self):
        # The generator writes to its working directory. Preserve 'NA' as sodium.
        generator = PARAMETERS / 'parse_smog_3spn2_explicit_ion_parameters.py'
        env = dict(os.environ, PYTHONPATH=str(TESTS.parent))
        with TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(generator)], cwd=tmp, env=env, check=True)
            options = dict(keep_default_na=False, na_values=['N/A'])
            expected = pd.read_csv(PARAMETERS / PARAMETER_CSV, **options)
            actual = pd.read_csv(Path(tmp) / PARAMETER_CSV, **options)
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-14)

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
        with (PARAMETERS / PARAMETER_CSV).open() as f:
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
        for ion in ('NA', 'MG', 'CL'):
            for residue in ('ASP', 'ARG'):
                with self.subTest(ion=ion, residue=residue):
                    self.check_pair(residue, ion)

    def test_ion_dna_and_ion_ion_short_range_energy_and_force(self):
        ions = ('NA', 'MG', 'CL')
        for i, ion in enumerate(ions):
            for partner in ('P',) + ions[:i + 1]:
                with self.subTest(partner=partner, ion=ion):
                    self.check_pair(partner, ion)

    def test_fixed_dielectric_cutoff(self):
        # The LAMMPS coul/diel cutoff is 12 Angstrom. Include a shorter
        # cutoff to verify that the LJ and hydration tails are independent.
        for partner, ion in [('P', 'NA'), ('NA', 'CL'), ('ASP', 'MG'), ('NA', 'NA')]:
            for cutoff in (12 * unit.angstrom, 0.5 * unit.nanometer):
                with self.subTest(partner=partner, ion=ion, cutoff=cutoff):
                    self.check_pair(partner, ion, cutoff)

    def test_dielectric_cutoff_boundary_and_pme(self):
        atoms = [('NA', 'NA'), ('CL', 'CL')]
        default_system = make_system(atoms)
        default_sr, default_pme = default_system.getForces()
        system = make_system(atoms, dielectric_cutoff=1.2 * unit.nanometer)
        sr, pme = system.getForces()
        self.assertEqual(mm.XmlSerializer.serialize(pme), mm.XmlSerializer.serialize(default_pme))
        self.assertAlmostEqual(default_sr.getCutoffDistance().value_in_unit(unit.nanometer), 2.45)
        # The protein LJ cutoff still sets a lower bound for the neighbor list.
        self.assertAlmostEqual(sr.getCutoffDistance().value_in_unit(unit.nanometer), 1.25)
        longer = make_system(atoms, dielectric_cutoff=2.6 * unit.nanometer)
        self.assertAlmostEqual(longer.getForce(0).getCutoffDistance().value_in_unit(unit.nanometer), 2.6)
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
        # At 1.2 nm the shifted LJ/hydration energies are zero. Only the
        # dielectric term would give a nonzero energy if the endpoint were included.
        context.setPositions([[0, 0, 0], [1.2, 0, 0]])
        state = context.getState(getEnergy=True, groups={11})
        self.assertAlmostEqual(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), 0, places=12)

    def test_invalid_dielectric_cutoff(self):
        for cutoff in (1.2, 1 * unit.picosecond, [1, 2] * unit.nanometer):
            with self.subTest(cutoff=cutoff), self.assertRaises(TypeError):
                make_system([('NA', 'NA')], dielectric_cutoff=cutoff)
        for value in (0, -1, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                make_system([('NA', 'NA')], dielectric_cutoff=value * unit.nanometer)

    def check_pair(self, partner, ion, dielectric_cutoff=None):
        # Read independent coefficients in LAMMPS real units, including pairs
        # with zero, one or two Gaussian terms. The log lists smaller types first.
        types = {'P': 1, 'ARG': 16, 'ASP': 18, 'NA': 35, 'MG': 36, 'CL': 37}
        charges = {'P': -1, 'ARG': 1, 'ASP': -1, 'NA': 1, 'MG': 2, 'CL': -1}
        product = charges[partner] * charges[ion]
        prefix = ['pair_coeff', str(types[partner]), str(types[ion])]
        peaks = []
        lj_params = dielectric_params = None
        for line in (LAMMPS / 'log.lammps.0').read_text().splitlines():
            fields = line.split('#', 1)[0].split()
            if fields[:3] != prefix:
                continue
            if fields[3] == 'lj/cut':
                lj_params = [float(v) for v in fields[4:]]
            elif fields[3:5] == ['coul/diel', '78']:
                dielectric_params = [float(v) / 10 for v in fields[5:]]
            elif fields[3] == 'gauss/cut':
                peaks.append(tuple(map(float, fields[5:8])))
        self.assertIsNotNone(lj_params)
        self.assertIsNotNone(dielectric_params)
        epsilon, sigma = lj_params[0] * 4.184, lj_params[1] / 10
        cutoff = lj_params[2] / 10 if len(lj_params) == 3 else 1.2
        r_d, zeta = dielectric_params
        correction_cutoff = (r_d + 10 * zeta if dielectric_cutoff is None
                             else dielectric_cutoff.value_in_unit(unit.nanometer))
        atom = {'P': ('P', 'DA'), 'ARG': ('CA', 'ARG'), 'ASP': ('CA', 'ASP')}.get(
            partner, (partner, partner))

        def lj(r):
            x = (sigma / r)**6
            return 4 * epsilon * x * (x - 1)

        def energy(r):
            value = lj(r) - lj(cutoff) if r < cutoff else 0.0
            if r < 1.2:
                for height, center, width in peaks:
                    gamma = height * 4.184 / (width * math.sqrt(2 * math.pi))
                    value += gamma * (math.exp(-0.5 * ((10 * r - center) / width)**2)
                                      - math.exp(-0.5 * ((12 - center) / width)**2))
            if r < correction_cutoff:
                dielectric = 41.6 + 36.4 * math.tanh((r - r_d) / zeta)
                value += product * 138.935457644 * (1 / dielectric - 1 / 78) / r
            return value

        system = make_system([(ion, ion), atom], dielectric_cutoff=dielectric_cutoff)
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
        # Include a contact distance even for pairs with no hydration peaks.
        distances = [sigma, cutoff - 0.025, cutoff + 0.025]
        if dielectric_cutoff is not None:
            distances.extend([correction_cutoff - 0.001, correction_cutoff + 0.001])
        distances.extend((center - width / 2) / 10 for _, center, width in peaks)
        for r in distances:
            context.setPositions([[0, 0, 0], [r, 0, 0]])
            state = context.getState(getEnergy=True, getForces=True, groups={11})
            self.assertAlmostEqual(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                                   energy(r), delta=1e-6)
            h = 1e-6
            force = state.getForces()[1][0].value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            self.assertAlmostEqual(force, (energy(r - h) - energy(r + h)) / (2 * h), delta=1e-5)

    @staticmethod
    def load_1apl_frame(dtype=np.float32):
        lines = (LAMMPS / 'data.prot_dna_ions').read_text().splitlines()
        atoms = pd.read_csv(LAMMPS / 'data.prot_dna_ions', sep=r'\s+',
                            skiprows=lines.index('Atoms') + 1, nrows=215,
                            names='id chainID resSeq type charge x y z'.split())
        np.testing.assert_array_equal(atoms.id, np.arange(1, 216))
        with DCDTrajectoryFile(str(LAMMPS / 'DUMP_Extract_temp300.dcd')) as dcd:
            xyz, lengths, angles = dcd.read(n_frames=1)
        np.testing.assert_equal(xyz.shape, (1, 215, 3))
        np.testing.assert_allclose(lengths[0], 200)
        np.testing.assert_allclose(angles[0], 90)
        positions = xyz[0].astype(dtype) / 10  # DCD file coordinates are in Angstrom.

        # The second strand in the PDB differs from the LAMMPS system. Read
        # the latter's P/S/base order, including its two terminal base type sets.
        dna = DNA3SPN2Parser()
        dna.atoms = atoms.iloc[59:183].reset_index(drop=True)
        dna.atoms['name'] = dna.atoms.type.map(dict(enumerate('PSATGCATGCATGC', start=1)))
        bases = dna.atoms.name.where(dna.atoms.name.isin(list('ATGC')))
        dna.atoms['resname'] = 'D' + bases.bfill()
        dna.parse_mol(temp_from_x3dna=False)
        return atoms, positions, dna

    def test_1apl_cross_stacking(self):
        """Both ion models must apply the same exclusion rule to the periodic DNA snapshot."""
        _, positions, dna = self.load_1apl_frame()
        results = []
        for cls in (SMOG3SPN2Model, SMOG3SPN2ExplicitIonModel):
            model = cls()
            model.append_mol(dna)
            model.create_system(top=None, box_a=20, box_b=20, box_c=20, remove_cmmotion=False)
            model.add_dna_cross_stackings()
            context = mm.Context(model.system, mm.VerletIntegrator(0.001),
                                 mm.Platform.getPlatformByName('CPU'), {'Threads': '1'})
            context.setPositions(positions[59:183])
            state = context.getState(getEnergy=True, getForces=True, groups={10})
            # OpenMM CPU with direct exclusions through three residues gives
            # -77.71969 kJ/mol. The old two-residue rule gives -77.93060.
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            self.assertAlmostEqual(energy, -77.71969, delta=0.0001)
            forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            self.assertTrue(np.isfinite(forces).all())
            results.append(forces)
        np.testing.assert_allclose(results[0], results[1], rtol=1e-12, atol=1e-9)

    def test_1apl_cpu_snapshot(self):
        """Evaluate one saved frame without integration, X3DNA or a LAMMPS executable."""
        atoms, positions, dna = self.load_1apl_frame()
        model = SMOG3SPN2ExplicitIonModel()
        with TemporaryDirectory() as tmp:
            pdb = parse_pdb(str(FIXTURE / '1apl.pdb'))
            protein = str(Path(tmp) / 'protein.pdb')
            write_pdb(pdb.loc[pdb.chainID == 'C'].reset_index(drop=True), protein)
            model.append_mol(SMOGParser.from_atomistic_pdb(protein, str(Path(tmp) / 'ca.pdb')))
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
