"""Evaluate all 12 force groups on 1APL with the optional reference settings."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import test_explicit_ion as fixture
from test_explicit_ion import mm, unit
from test_explicit_ion_reference import evaluate
from openabc.forcefields import SMOG3SPN2ExplicitIonModel
from openabc.forcefields.explicit_ion_analysis import ExplicitIonEnergy
from openabc.forcefields.parsers import SMOGParser
from openabc.utils import parse_pdb, write_pdb
from openabc.utils.lammps import read_lammps_dump


def build_snapshot(native_path, *, bonded_energy_scale=2.5, exclude_native_pairs=True):
    atoms, xyz, dna = fixture.ExplicitIonTests.load_1apl_frame(dtype=np.float64)
    model = SMOG3SPN2ExplicitIonModel()
    with TemporaryDirectory() as tmp:
        pdb = parse_pdb(str(fixture.FIXTURE / '1apl.pdb'))
        protein = str(Path(tmp) / 'protein.pdb')
        write_pdb(pdb.loc[pdb.chainID == 'C'].reset_index(drop=True), protein)
        parser = SMOGParser.from_atomistic_pdb(protein, str(Path(tmp) / 'ca.pdb'), default_parse=False)
        parser.parse_mol(native_pair_file=native_path, native_atom_ids=atoms.id[:59],
                         bonded_energy_scale=bonded_energy_scale, exclude_native_pairs=exclude_native_pairs)
        model.append_mol(parser)
        model.append_mol(dna)
        model.append_ions('NA', 32, coord=xyz[183:])

        # Exercise ID mapping and image reconstruction using a reordered copy
        # of this same frame. Displace one bonded CA by one periodic image.
        dump = Path(tmp) / 'frame.dump'
        coords = xyz * 10
        coords[6, 0] += 200
        with dump.open('w') as out:
            out.write('ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n215\n')
            out.write('ITEM: BOX BOUNDS pp pp pp\n0 200\n0 200\n0 200\nITEM: ATOMS id x y z\n')
            for tag, row in reversed(list(zip(atoms.id, coords))):
                print(tag, *row, file=out)
        bonds = np.vstack([table[['a1', 'a2']].values for table in (model.protein_bonds, model.dna_bonds)])
        (_, imported, box), = read_lammps_dump(dump, atoms.id, bonds=bonds)
        np.testing.assert_allclose(imported, xyz, rtol=0, atol=1e-13)

    model.create_system(top=None, box_a=box[0, 0], box_b=box[1, 1], box_c=box[2, 2], remove_cmmotion=False)
    model.add_protein_bonds()
    model.add_protein_angles()
    model.add_protein_dihedrals()
    model.add_native_pairs()
    model.add_dna_bonds()
    model.add_dna_angles()
    model.add_dna_stackings()
    model.add_dna_dihedrals()
    model.add_dna_base_pairs()
    model.add_dna_cross_stackings()
    model.parse_all_exclusions()
    model.add_all_vdwl_elec(dielectric_cutoff=1.2 * unit.nanometer, pme_ewald_tolerance=1e-6,
                            pme_cutoff=4.5 * unit.nanometer)
    return model.system, imported


def check_snapshot(native_path):
    system, xyz = build_snapshot(native_path)
    by_group = {force.getForceGroup(): force for force in system.getForces()}
    native, sr, pme = by_group[4], by_group[11], by_group[12]
    np.testing.assert_equal(pme.getCutoffDistance().value_in_unit(unit.nanometer), 4.5)
    np.testing.assert_equal(pme.getEwaldErrorTolerance(), 1e-6)
    excluded = {tuple(sr.getExclusionParticles(i)) for i in range(sr.getNumExclusions())}
    exceptions = {tuple(pme.getExceptionParameters(i)[:2]) for i in range(pme.getNumExceptions())}
    contacts = {tuple(native.getBondParameters(i)[:2]) for i in range(native.getNumBonds())}
    if not contacts or not contacts.issubset(excluded) or excluded != exceptions:
        raise AssertionError('Inconsistent native, short-range and PME exclusions')

    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
    energy, forces = evaluate(context, xyz)
    groups = [evaluate(context, xyz, {i}) for i in range(1, 13)]
    np.testing.assert_allclose(sum(e for e, _ in groups), energy, atol=1e-9, rtol=0)
    np.testing.assert_allclose(sum(f for _, f in groups), forces, atol=1e-9, rtol=0)
    # Sample one force component each on protein, DNA and sodium.
    for index in [(6, 1), (82, 0), (190, 2)]:
        h = np.zeros_like(xyz)
        h[index] = 1e-6
        derivative = (evaluate(context, xyz - h)[0] - evaluate(context, xyz + h)[0]) / 2e-6
        np.testing.assert_allclose(forces[index], derivative, atol=1e-5, rtol=0)
    del context

    diagnostic = ExplicitIonEnergy(system)
    parts = diagnostic.evaluate(xyz)
    np.testing.assert_allclose([parts['raw_short_range'], parts['pme'], parts['nonbonded_total']],
                               [groups[10][0], groups[11][0], groups[10][0] + groups[11][0]],
                               atol=1e-9, rtol=0)
    del diagnostic

    cpu = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('CPU'), {'Threads': '1'})
    cpu_energy, cpu_forces = evaluate(cpu, xyz)
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise AssertionError('Nonfinite energy or force')
    np.testing.assert_allclose(cpu_energy, energy, atol=1e-3, rtol=0)
    np.testing.assert_allclose(cpu_forces, forces, atol=2e-3, rtol=0)
    print(f'{len(contacts)} contacts, {len(excluded)} exclusions, {energy:.9f} kJ/mol, '
          f'CPU differences {abs(cpu_energy - energy):.3g} kJ/mol and '
          f'{np.max(np.abs(cpu_forces - forces)):.3g} kJ/mol/nm (max component)')
    return energy


class TestCombinedSnapshot(unittest.TestCase):
    def test_combined_snapshot(self):
        # A small contact list keeps the standard suite independent of external files.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'contacts.txt'
            path.write_text('7 11 ca 0.6 6 0.5 1e7 9\n2 45 ca 0.8 12 0.5 1.5e7 15\n')
            self.assertAlmostEqual(check_snapshot(path), -1084.061675, delta=0.002)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path, help='1APL ca_pair_list.txt with protein atom IDs 1 to 59')
    check_snapshot(cli.parse_args().path)
