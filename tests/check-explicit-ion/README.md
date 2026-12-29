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
