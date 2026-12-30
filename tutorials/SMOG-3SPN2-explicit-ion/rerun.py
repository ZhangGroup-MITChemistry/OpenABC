"""Recompute potential energies for the tutorial trajectory on a fresh CPU Context."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from mdtraj.formats import DCDTrajectoryFile

try:
    import openmm as mm
    import openmm.unit as unit
except ImportError:
    import simtk.openmm as mm
    import simtk.unit as unit

from openabc.forcefields.explicit_ion_analysis import ExplicitIonEnergy


def replay(output):
    """Return energies in kJ/mol. The DCD stores single-precision coordinates in angstroms."""
    system = mm.XmlSerializer.deserialize((output / 'system.xml').read_text())
    recorded = pd.read_csv(output / 'energy.csv')
    cpu = mm.Platform.getPlatformByName('CPU')
    context = mm.Context(system, mm.VerletIntegrator(0.001), cpu, {'Threads': '1'})
    analysis = ExplicitIonEnergy(system, platform='CPU', properties={'Threads': '1'})
    rows = []
    with DCDTrajectoryFile(str(output / 'trajectory.dcd')) as trajectory:
        xyz, lengths, angles = trajectory.read()
    if xyz.shape != (len(recorded), system.getNumParticles(), 3) or not len(recorded):
        raise ValueError('Check that the DCD, XML and CSV come from the same run')
    np.testing.assert_allclose(angles, 90, atol=1e-4)
    for coordinates, sides in zip(xyz, lengths):
        box = np.diag(sides.astype(float) / 10)
        positions = coordinates.astype(float) / 10
        context.setPeriodicBoxVectors(*box)
        context.setPositions(positions)
        state = context.getState(getEnergy=True)
        total = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        parts = analysis.evaluate(positions, box)
        nonbonded = context.getState(getEnergy=True, groups={11, 12}).getPotentialEnergy()
        np.testing.assert_allclose(parts['nonbonded_total'], nonbonded.value_in_unit(unit.kilojoule_per_mole),
                                   atol=0.005, rtol=0)
        rows.append((total, parts['lj_hydration'], parts['full_electrostatics']))
    recorded[['rerun_kj_mol', 'lj_hydration', 'full_electrostatics']] = rows
    recorded['delta_kj_mol'] = recorded.rerun_kj_mol - recorded.potential_kj_mol
    recorded.to_csv(output / 'rerun.csv', index=False)
    error = recorded.delta_kj_mol.abs().max()
    print(f'Maximum absolute replay difference {error:.6g} kJ/mol')
    if not np.isfinite(recorded.to_numpy()).all() or error > 0.05:
        raise RuntimeError('Replay check failed. Inspect rerun.csv and the input files.')
    return recorded


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path, default=Path('output'), nargs='?')
    print(replay(cli.parse_args().output).to_string(index=False))
