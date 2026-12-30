# 1APL with explicit ions on a CPU

Build a SMOG + 3SPN2 protein–DNA complex from the [1APL structure in this
checkout](../../tests/check-explicit-ion/1apl.pdb). Add NaCl, neutralize
the system, minimize it, run 1 ps of dynamics and compare the recorded
potential energy with a CPU replay of each saved frame.

## Run the example

Start at the repository root in an environment with Python and OpenMM.
The scripts and notebook try `openmm` first and fall back to
`simtk.openmm` and `simtk.unit` for older installations.
Install this checkout so that the example uses its explicit-ion model.
Python 3.12 and OpenMM 8.4 were tested on macOS. The tutorial needs
neither a GPU nor a local installation of LAMMPS, PDBFixer or X3DNA.

```sh
python -m pip install -e .
cd tutorials/SMOG-3SPN2-explicit-ion
export OPENMM_CPU_THREADS=2
python run.py
```

For a guided run with a plot, install JupyterLab and Matplotlib in the
same environment and open [explicit_ion.ipynb](explicit_ion.ipynb) from
this directory. Run the cells in order. The notebook uses the functions
in [run.py](run.py) and [rerun.py](rerun.py).

```sh
python -m pip install jupyterlab matplotlib
jupyter lab explicit_ion.ipynb
```

The script writes to `output/` and the notebook to `output-notebook/`.
Rerunning replaces the files in the selected directory. Use `--output`
to keep separate runs.

## What to check

1. **Structure.** Select chain C (59 Cα sites) and DNA chains A and B
   (124 sites). The two DNA strands and the protein move together to
   the center of a 20 nm cube. Only ions are inserted randomly. The
   supplied DNA heavy atoms are coarse-grained directly. Setting
   `temp_from_x3dna=False` uses the input geometry as the bonded
   reference, which can differ from an X3DNA template.
2. **Charge.** The protein contributes +8 e and 40 phosphates contribute
   −40 e. At 100 mM, the number of NaCl formula units is
   `round(0.100 * 20**3 * 1e-24 * 6.02214076e23) = 482`. Add 32 Na⁺
   counterions for **514 Na⁺, 482 Cl⁻ and 1,179 particles in total**.
   The script checks charge neutrality from the PME particles.
3. **Forces.** The example uses shadow contacts and the default
   [native-pair exclusions](../../README-explicit-ion-nucl-dev.md#nonbonded-interactions-between-native-pairs-u5).
   Call `parse_all_exclusions()` after assembling the model and before
   adding the short-range and PME forces. The example keeps the model's
   default cutoffs and PME tolerance.
4. **Dynamics.** Check that minimization lowers the potential energy.
   The simulation uses a Langevin middle integrator at 300 K with
   1 ps⁻¹ friction and a 10 fs time step. The script checks for finite
   energies and forces every 20 steps. This short run tests setup and
   integration. It does not establish equilibration or binding stability.

To try 5 mM MgCl₂ in addition to 100 mM NaCl, add 24 Mg²⁺ and 48 Cl⁻
through the concentration options. The following example also keeps
ordinary LJ and electrostatic interactions on native contacts, subject
to bonded exclusions. Omit `--overlay-native` to change only the salt.

```sh
python run.py --nacl-mm 100 --mgcl2-mm 5 --overlay-native --output output-mg
```

## Replay the trajectory

The script runs this check automatically. To repeat it without running
dynamics, keep the files from one run together and execute

```sh
python rerun.py output
```

| Output | Purpose |
|---|---|
| `protein.pdb`, `ca.pdb` | Selected protein and coarse-grained Cα structure |
| `start.pdb`, `trajectory.dcd` | Initial structure and five saved frames for visualization |
| `system.xml` | OpenMM System with all force parameters and exclusions |
| `energy.csv` | Potential energy at the saved steps |
| `rerun.csv` | Recorded and recomputed potential energies, nonbonded contributions and differences |

The replay uses a fresh CPU Context, reads the box from each DCD frame
and converts Å to nm. All CSV energies are in kJ/mol.
`delta_kj_mol` is replay minus recorded potential energy.
`lj_hydration` and `full_electrostatics` sum to the energy of groups 11
and 12. The latter includes the dielectric correction exactly once.

Small differences are expected from single-precision DCD coordinates
and numerical summation. On the tested Mac the largest absolute difference
was 0.00172 kJ/mol for the default run. The example allows 0.05 kJ/mol
for replay and 0.005 kJ/mol for the nonbonded decomposition. These are
checks for this short workflow. If a check fails, verify the particle
order, units and that the CSV, XML and DCD belong to the same run.

For an [OpenMM–LAMMPS CPU comparison](../../tests/check-explicit-ion/README.md#cpu-comparison-with-lammps),
use the separate 215-particle snapshot. Its DNA sequence, ions and
parameters differ from this tutorial. See the [model guide](../../README-explicit-ion-nucl-dev.md)
for the potentials and validation limits.
