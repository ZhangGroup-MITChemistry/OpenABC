"""Build 1APL with explicit ions, run short CPU dynamics and replay the DCD."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit
except ImportError:
    import simtk.openmm as mm
    import simtk.openmm.app as app
    import simtk.unit as unit

from openabc.forcefields import SMOG3SPN2ExplicitIonModel
from openabc.forcefields.parsers import DNA3SPN2Parser, SMOGParser
from openabc.lib import _amino_acids, _dna_nucleotides, df_sodium_ion, df_magnesium_ion, df_chloride_ion
from openabc.utils import insert_molecules_dataframe, parse_pdb, write_pdb
from rerun import replay

INPUT = Path(__file__).resolve().parents[2] / 'tests' / 'check-explicit-ion' / '1apl.pdb'
XYZ = ['x', 'y', 'z']
SIDE = 20.0  # nm
SEED = 123


def parse_complex(output, exclude_native_pairs=True):
    """Select the two DNA strands and only the chain C protein from 1APL."""
    output.mkdir(parents=True, exist_ok=True)
    atoms = parse_pdb(str(INPUT))
    protein_atoms = atoms[(atoms.chainID == 'C') & atoms.resname.isin(_amino_acids)].copy()
    protein_atoms['serial'] = np.arange(1, len(protein_atoms) + 1)
    write_pdb(protein_atoms, str(output / 'protein.pdb'))
    protein = SMOGParser.from_atomistic_pdb(
        str(output / 'protein.pdb'), str(output / 'ca.pdb'), default_parse=False)
    protein.parse_mol(exclude_native_pairs=exclude_native_pairs)

    # The supplied DNA has the heavy atoms needed for direct coarse graining.
    dna_atoms = atoms[atoms.chainID.isin(['A', 'B']) & atoms.resname.isin(_dna_nucleotides)]
    dna = DNA3SPN2Parser()
    dna.atoms = dna.aa_to_cg(dna_atoms)
    dna.parse_mol(temp_from_x3dna=False)
    if len(protein.atoms) != 59 or len(dna.atoms) != 124:
        raise ValueError('Unexpected 1APL chain selection')
    return protein, dna


def ion_counts(protein, dna, nacl_mm=100, mgcl2_mm=0):
    """Add whole salt formula units, then monovalent counterions."""
    if not all(np.isfinite(c) and c >= 0 for c in (nacl_mm, mgcl2_mm)):
        raise ValueError('Salt concentrations must be finite and nonnegative')
    charge = int(protein.atoms.charge.sum()) - int((dna.atoms.name == 'P').sum())
    per_mm = 1e-3 * SIDE**3 * 1e-24 * 6.02214076e23
    nacl, mgcl2 = round(nacl_mm * per_mm), round(mgcl2_mm * per_mm)
    return {'NA': nacl + max(-charge, 0), 'MG': mgcl2, 'CL': nacl + 2 * mgcl2 + max(charge, 0)}


def assemble(protein, dna, counts, output):
    """Preserve the complex and insert only the ions at random positions."""
    model = SMOG3SPN2ExplicitIonModel()
    model.append_mol(protein)
    model.append_mol(dna)
    packed = model.atoms.copy()
    # PDB DataFrames use angstroms. Center both molecules with one translation.
    packed[XYZ] = packed[XYZ] - packed[XYZ].mean() + 10 * SIDE / 2
    np.random.seed(SEED)
    for name, template in [('NA', df_sodium_ion), ('MG', df_magnesium_ion), ('CL', df_chloride_ion)]:
        count = counts[name]
        if not count:
            continue
        first = len(packed)
        packed = insert_molecules_dataframe(template, count, radius=0.35, existing_atoms=packed,
                                            box=[SIDE] * 3)
        if len(packed) != first + count:
            raise ValueError('Incomplete ion placement. Try a lower salt concentration.')
        packed.loc[first:, 'resSeq'] = np.arange(first + 1, len(packed) + 1)
        model.append_ions(name, count, coord=packed[XYZ].to_numpy()[first:] / 10)

    packed['serial'] = np.arange(1, len(packed) + 1)
    packed['charge'] = ''
    write_pdb(packed, str(output / 'start.pdb'), write_TER=True)
    topology = app.PDBFile(str(output / 'start.pdb')).topology
    if topology.getNumAtoms() != len(packed):
        raise ValueError('PDB topology and model have different particle counts')
    topology.setUnitCellDimensions(mm.Vec3(SIDE, SIDE, SIDE) * unit.nanometer)
    model.create_system(topology, box_a=SIDE, box_b=SIDE, box_c=SIDE)
    return model, packed[XYZ].to_numpy(dtype=float) * unit.angstrom


def add_forces(model):
    """Create groups 1–12 and verify neutrality using the actual PME particles."""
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
    model.add_all_vdwl_elec()

    pme = next(f for f in model.system.getForces() if isinstance(f, mm.NonbondedForce))
    scaled = sum(pme.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                 for i in range(pme.getNumParticles()))
    if abs(scaled) > 1e-8:
        raise ValueError('Non-neutral PME system')
    print(f'{pme.getNumParticles()} particles, net charge 0 e')


def simulate(model, positions, output, steps=100):
    """Minimize and save coordinates and potential energy at the same steps."""
    interval = 20
    if steps <= 0 or steps % interval:
        raise ValueError('Use a positive multiple of 20 steps')
    temperature = 300 * unit.kelvin
    integrator = mm.LangevinMiddleIntegrator(temperature, 1 / unit.picosecond, 10 * unit.femtosecond)
    integrator.setRandomNumberSeed(SEED)
    model.set_simulation(integrator, 'CPU', init_coord=positions)
    sim = model.simulation
    (output / 'system.xml').write_text(mm.XmlSerializer.serialize(model.system))
    kj = unit.kilojoule_per_mole
    before = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kj)
    sim.minimizeEnergy(maxIterations=100)
    after = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kj)
    print(f'Minimization (kJ/mol)  {before:.3f} -> {after:.3f}')
    if not np.isfinite([before, after]).all() or after > before:
        raise RuntimeError('Check the initial coordinates and minimization')
    sim.context.setVelocitiesToTemperature(temperature, SEED)
    rows = []
    with (output / 'trajectory.dcd').open('wb') as stream:
        dcd = app.DCDFile(stream, model.top, integrator.getStepSize(), firstStep=interval, interval=interval)
        for step in range(interval, steps + 1, interval):
            sim.step(interval)
            state = sim.context.getState(getPositions=True, getEnergy=True, getForces=True)
            energy = state.getPotentialEnergy().value_in_unit(kj)
            forces = state.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer)
            if not np.isfinite(energy) or not np.isfinite(forces).all():
                raise RuntimeError(f'Nonfinite energy or force at step {step}')
            dcd.writeModel(state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors())
            rows.append((step, state.getTime().value_in_unit(unit.picosecond), energy))
    pd.DataFrame(rows, columns=['step', 'time_ps', 'potential_kj_mol']).to_csv(output / 'energy.csv', index=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path('output'))
    cli.add_argument('--nacl-mm', type=float, default=100, help='NaCl concentration in mM')
    cli.add_argument('--mgcl2-mm', type=float, default=0, help='MgCl2 concentration in mM')
    cli.add_argument('--steps', type=int, default=100, help='Positive multiple of 20')
    cli.add_argument('--overlay-native', action='store_true', help='Keep ordinary interactions on native pairs')
    args = cli.parse_args()
    protein, dna = parse_complex(args.output, exclude_native_pairs=not args.overlay_native)
    counts = ion_counts(protein, dna, args.nacl_mm, args.mgcl2_mm)
    print('Ion counts', counts)
    model, positions = assemble(protein, dna, counts, args.output)
    add_forces(model)
    simulate(model, positions, args.output, args.steps)
    print(replay(args.output).to_string(index=False))
