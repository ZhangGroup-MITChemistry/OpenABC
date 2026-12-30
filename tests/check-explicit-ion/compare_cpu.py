"""Compare the archived 215-particle 1APL frame with a LAMMPS CPU single point."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import openmm as mm
    import openmm.unit as unit
except ImportError:
    import simtk.openmm as mm
    import simtk.unit as unit

from openabc.forcefields.explicit_ion_analysis import ExplicitIonEnergy
from test_explicit_ion_integration import build_snapshot

# LAMMPS 5 Nov 2016 with the 3SPN2 PR #5 changes, special_bonds lj 0 0 0,
# PPPM 1e-7 and pair_modify shift yes. See README.md for the exact inputs.
REFERENCE = {
    'bond': 23.6116444888,
    'angle + stacking': -73.5191223247,
    'dihedral': -111.505785746,
    'vdW': -179.869646735,
    'electrostatics': -22.9297868232 + 29.6832331023,
    'potential': -334.529464038,
}
PAIR_HASH = '6bfed42f1d504fe9be683184511ce880ce8cf09bfc01b10af25a74ee583a3af6'


def compare(path):
    # Ignore CRLF differences when checking a Git checkout on Windows.
    if hashlib.sha256(path.read_text().encode()).hexdigest() != PAIR_HASH:
        raise ValueError('Use the public 111-contact ca_pair_list.txt linked in README.md')
    system, xyz = build_snapshot(path, bonded_energy_scale=3.75, exclude_native_pairs=False)
    cpu = mm.Platform.getPlatformByName('CPU')
    context = mm.Context(system, mm.VerletIntegrator(0.001), cpu, {'Threads': '1'})
    context.setPositions(xyz)
    parts = ExplicitIonEnergy(system, platform='CPU', properties={'Threads': '1'}).evaluate(xyz)

    def energy(groups=-1):
        state = context.getState(getEnergy=True, groups=groups)
        return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    # LAMMPS assigns the dielectric correction to electrostatics.
    values = {
        'bond': energy({1, 5}),
        'angle + stacking': energy({2, 6, 7}),
        'dihedral': energy({3, 8}),
        'vdW': energy({4, 9, 10}) + parts['lj_hydration'],
        'electrostatics': parts['full_electrostatics'],
        'potential': energy(),
    }
    table = pd.DataFrame({'LAMMPS': REFERENCE, 'OpenMM': pd.Series(values) / 4.184})
    table['OpenMM - LAMMPS'] = table.OpenMM - table.LAMMPS
    print('1APL single-frame energies (kcal/mol)')
    print(table.to_string(float_format=lambda x: f'{x:.8f}'))
    np.testing.assert_allclose(table.OpenMM.iloc[:-1].sum(), table.OpenMM['potential'], atol=1e-4, rtol=0)
    return table


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path, help='Public 1APL ca_pair_list.txt')
    compare(cli.parse_args().path)
