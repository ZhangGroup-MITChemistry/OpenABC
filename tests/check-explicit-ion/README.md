# Quick explicit-ion checks

From the repository root, run the tests in a Python environment with OpenABC's dependencies.

```sh
python -m unittest discover -s tests -p test_explicit_ion.py -v -b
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
