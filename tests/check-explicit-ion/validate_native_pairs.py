"""Check a 1APL USER-SMOG ca list on the saved DCD frame without running MD."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mdtraj.formats import DCDTrajectoryFile
try:
    import openmm as mm
    from openmm import unit
except ImportError:
    import simtk.openmm as mm
    from simtk import unit

from openabc.forcefields import SMOG3SPN2ExplicitIonModel
from openabc.forcefields.parsers import SMOGParser
from openabc.utils import parse_pdb, write_pdb


def validate(path):
    root = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        pdb = parse_pdb(str(root / '1apl.pdb'))
        protein = str(Path(tmp) / 'protein.pdb')
        write_pdb(pdb.loc[pdb.chainID == 'C'].reset_index(drop=True), protein)
        parser = SMOGParser.from_atomistic_pdb(protein, str(Path(tmp) / 'ca.pdb'), default_parse=False)
        parser.parse_mol(native_pair_file=path)
    with DCDTrajectoryFile(str(root / 'lammps-output' / 'DUMP_Extract_temp300.dcd')) as dcd:
        positions, lengths, _ = dcd.read(n_frames=1)
    xyz = positions[0, :len(parser.atoms)].astype(float)
    box = lengths[0].astype(float)

    model = SMOG3SPN2ExplicitIonModel()
    model.append_mol(parser)
    model.create_system(top=None, box_a=box[0]/10, box_b=box[1]/10, box_c=box[2]/10,
                        remove_cmmotion=False)
    model.add_native_pairs()
    context = mm.Context(model.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
    context.setPositions(xyz * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True, groups={4})
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    # Independent USER-SMOG formula in real units, including the cutoff shift.
    table = np.loadtxt(path, usecols=(0, 1, 3, 4, 5, 6, 7), ndmin=2)
    i, j = table[:, :2].astype(int).T - 1
    epsilon, mu, sigma, a, cutoff = table[:, 2:].T

    def potential(r):
        gaussian = np.exp(-0.5 * ((r - mu) / sigma)**2)
        return epsilon * ((1 - gaussian) * a / r**12 - gaussian)

    def reference(q):
        delta = q[i] - q[j]
        delta -= box * np.rint(delta / box)
        r = np.linalg.norm(delta, axis=1)
        return 4.184 * np.sum(potential(np.minimum(r, cutoff)) - potential(cutoff))

    expected = np.empty_like(xyz)
    for idx in np.ndindex(xyz.shape):
        h = np.zeros_like(xyz)
        h[idx] = 1e-5  # Angstrom
        expected[idx] = (reference(xyz - h) - reference(xyz + h)) / (2 * 1e-6)
    np.testing.assert_allclose(energy, reference(xyz), atol=1e-10, rtol=0)
    np.testing.assert_allclose(forces, expected, atol=1e-6, rtol=0)
    print(f'{len(table)} contacts, {energy:.10f} kJ/mol, '
          f'max force error {np.max(np.abs(forces - expected)):.3g} kJ/mol/nm')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path, help='ca_pair_list.txt with 1APL protein IDs 1 to 59')
    validate(cli.parse_args().path)
