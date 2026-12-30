# Quick explicit-ion checks

From the repository root, run the tests in a Python environment with OpenABC's dependencies.

```sh
python -m unittest discover -s tests -p 'test_explicit_ion*.py' -v -b
```

The tests use OpenMM's CPU and Reference platforms. They need no GPU, X3DNA,
LAMMPS executable or MD integration. They regenerate the parameter CSV in a
temporary directory and compare all 34 rows with the packaged values. They
also check PME charges and defaults, hydration amplitudes and LJ cutoffs.

Pair tests cover Na⁺, Mg²⁺ and Cl⁻ with ARG, ASP, DNA phosphate and each other
(15 combinations including like ions). They use coefficients from the LAMMPS
log to calculate short-range energies and finite-difference forces. The tests
cover the default dielectric correction cutoff of `r_D + 10*zeta`.
Additional checks use the [fixed cutoff option](../../README-explicit-ion-nucl-dev.md#fixed-dielectric-correction-cutoff-u3)
at 1.2 nm (the archived LAMMPS range) and 0.5 nm to verify that LJ and
hydration remain active beyond a shorter dielectric cutoff.

The single-frame test uses the 215 particles in `lammps-output`. Particles
1–59 are Cα beads from chain C of 1APL, 60–183 are DNA, and 184–215 are Na⁺.
The second DNA strand differs from the PDB, so the test reads DNA types from
`data.prot_dna_ions`. It checks exclusions, a saved OpenMM short-range energy,
and the factor of 78 in PME energies and forces using the same coordinates.
This validates the nonbonded terms locally. A direct comparison of total
energies between engines would require matching LAMMPS output for that frame.

## Optional native contact check

Save the [public 1APL list](https://github.com/ZhangGroup-MITChemistry/Explicit_Ion_Chromatin/blob/c38af2f2f090c66492af4340516f2c5b5eee9516/Examples/protein_DNA/setup/post_processing/prot_list_files/ca_pair_list.txt)
as `ca_pair_list.txt` and run the following command from the repository root.

```sh
PYTHONPATH=. python tests/check-explicit-ion/validate_native_pairs.py ca_pair_list.txt
```

The script evaluates group 4 on the saved DCD frame. It independently
reads the source list in real units and evaluates the shifted
[USER-SMOG potential](https://github.com/ZhangGroup-MITChemistry/Explicit_Ion_Chromatin/blob/c38af2f2f090c66492af4340516f2c5b5eee9516/Code/USER-SMOG/pair_list.cpp).
It checks the energy within 1e-10 kJ/mol and every force component within
1e-6 kJ/mol/nm using central differences with a 1e-6 nm displacement.
The standard test suite uses small local examples and needs no download.

## Combined 1APL check

Use the same public 111-contact file as above to run the combined check.

```sh
PYTHONPATH=. python tests/test_explicit_ion_integration.py ca_pair_list.txt
```

The [integration test](../test_explicit_ion_integration.py) converts the saved
DCD frame to nm in float64. It reverses the atom records and moves one CA by
a box length in a temporary text dump, then checks that import restores
the original positions. The test builds all 12 force groups with the
imported contacts, a fixed dielectric cutoff and explicit PME settings.
The DNA template comes from the LAMMPS data file. No X3DNA run is needed.

On Reference, the test checks the group sums, the separate energy report
and three force components by central differences. It compares the total
energy and every force component with single-thread CPU results using
absolute tolerances of 0.001 kJ/mol and 0.002 kJ/mol/nm, respectively.
The default unittest run uses two synthetic contacts to exercise the same
workflow offline. Its energy differs from the public-list result.

## CPU comparison with LAMMPS

Use the [public 111-contact file](#optional-native-contact-check) and
the single saved 215-particle DCD frame. From the repository root run

```sh
PYTHONPATH=.:tests python tests/check-explicit-ion/compare_cpu.py ca_pair_list.txt
```

[compare_cpu.py](compare_cpu.py) recomputes the OpenMM column on CPU
and compares it with a recorded LAMMPS CPU single point. It verifies the
contact file by SHA-256. The LAMMPS column comes from a fresh `run 0`
on the exact DCD coordinates. The original trajectory log lacks an
unambiguous step identifier for the extracted frame.

| Energy (kcal/mol) | LAMMPS | OpenMM CPU | OpenMM − LAMMPS |
|---|---:|---:|---:|
| Bonds | 23.611644 | 23.611690 | +0.000045 |
| Angles and stacking | −73.519122 | −73.519133 | −0.000010 |
| Dihedrals | −111.505786 | −111.505799 | −0.000013 |
| vdW including native pairs and DNA pairing | −179.869647 | −179.869678 | −0.000031 |
| Electrostatics including dielectric correction | 6.753446 | 6.760482 | +0.007036 |
| **Total potential** | **−334.529464** | **−334.522437** | **+0.007027** |

The single-frame comparison passed. The largest residual is in electrostatics.
These results establish close energy agreement for the settings below.
They do not establish force or trajectory agreement.

- **OpenMM 8.4.** The comparison uses the same box, coordinates and DNA
  template as the combined check. It uses the public protein strengths
  (`bonded_energy_scale=3.75`) and allows ordinary interactions on native
  pairs (`exclude_native_pairs=False`). The imported Gaussian contacts
  retain their own strengths. The dielectric cutoff is 1.2 nm, the PME
  cutoff is 4.5 nm and the tolerance is 1e-6. No postprocessing multiplier
  is applied. The standard OpenABC settings with shadow contacts gave
  −307.413048 kcal/mol on this frame.
- **LAMMPS 5 Nov 2016.** The serial build used the local archived source
  with USER-SMOG, the 3SPN2 PR #5 correction and minimum-image native
  pairs. The executable and source archive are separate from this checkout.
  The seven lists came from [the public protein and DNA setup](https://github.com/ZhangGroup-MITChemistry/Explicit_Ion_Chromatin/tree/c38af2f2f090c66492af4340516f2c5b5eee9516/Examples/protein_DNA/setup/post_processing)
  under `prot_list_files` and `dna_list_files`. For the single point,
  replace the atom coordinates in [the data file](lammps-output/data.prot_dna_ions)
  in ID order with the [DCD frame](lammps-output/DUMP_Extract_temp300.dcd)
  in Å. Keep the 200 Å cube, topology and charges. Use the resolved force
  styles and coefficients from [the log](lammps-output/log.lammps.0),
  including `pair_modify shift yes`, `special_bonds lj 0 0 0`, dielectric
  78 and the 20 Å Coulomb cutoff. Set `kspace_style pppm 1e-7` and
  evaluate `run 0` without minimization or dynamics. Using the log's
  original PPPM setting of 1e-4 gave −334.573631 kcal/mol.

The [CPU tutorial](../../tutorials/SMOG-3SPN2-explicit-ion/README.md) instead
checks an OpenMM trajectory against its own saved coordinates.
