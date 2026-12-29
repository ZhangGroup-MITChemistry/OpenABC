# Explicit ions in the SMOG + 3SPN2 nucleosome model

[`SMOG3SPN2ExplicitIonModel`](openabc/forcefields/smog_3spn2_explicit_ion_model.py)
implements the explicit-ion model of Lin and Zhang [1] in OpenMM. It adds
Na⁺ (`NA`), Mg²⁺ (`MG`) and Cl⁻ (`CL`) to coarse-grained protein and DNA.
The model uses periodic electrostatics with explicit ions providing the screening.

For a periodic system, call `model.parse_all_exclusions()` before
`model.add_all_vdwl_elec()`. The latter adds both [nonbonded forces](openabc/forcefields/functional_terms/nonbonded_terms.py)
with the same excluded pairs. The separate `add_all_vdwl()` and `add_all_elec()`
methods are disabled for this model.

| Default force group | OpenMM force | Contributions |
|---|---|---|
| 11 | `CustomNonbondedForce` | Lennard-Jones (LJ), hydration and the short-range dielectric correction |
| 12 | `NonbondedForce` | Particle mesh Ewald (PME) electrostatics at a relative dielectric of 78 |

To compare electrostatic energies, add just the dielectric correction from
group 11 to the PME energy in group 12. Summing both groups in full gives
the total nonbonded energy.

## Nonbonded potential

$$
U_{\mathrm{nonbonded}} = U_{\mathrm{LJ}} + U_{\mathrm{hydr}} + U_{\mathrm{PME}} + U_{\mathrm{corr}}.
$$

The [parameter table](openabc/forcefields/parameters/smog_3spn2_explicit_ion_parameters.csv)
uses nm and kJ/mol. `P` denotes a DNA phosphate, `AA+` denotes ARG or LYS,
and `AA-` denotes ASP or GLU. The model treats HIS as neutral.

### Lennard-Jones interactions

For each interacting pair, the model subtracts the LJ energy at the pair's
cutoff $r_c$ and sets the energy to zero beyond it.

$$
V(r) = 4\epsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right],
\qquad U_{\mathrm{LJ}}(r) = V(r) - V(r_c) \quad (r \le r_c).
$$

The Weeks–Chandler–Andersen (WCA) cutoff $r_c = 2^{1/6}\sigma$ leaves only
the repulsive part of the shifted potential. The following cutoffs apply to
the LJ term alone. Hydration and the dielectric correction have separate ranges.

| Pair | LJ cutoff |
|---|---|
| Protein–DNA | WCA with $\sigma = 0.57$ nm |
| Ion–protein, including all six ion–`AA+` and ion–`AA-` combinations | WCA with the ion-specific $\sigma$ |
| Ion–DNA sugar or base | WCA with the pair-specific $\sigma$ |
| Ion–phosphate, ion–ion and phosphate–phosphate | 1.2 nm |

Protein–protein pairs use the [Miyazawa–Jernigan parameters](openabc/forcefields/parameters/pp_MJ.csv).
Other DNA–DNA pairs retain the 3SPN2 parameters.

### Hydration

A pair can have zero, one or two Gaussian hydration terms. The model shifts
each active Gaussian to zero at $r_h = 1.2$ nm and omits it beyond that distance.

$$
G(r) = \gamma \exp\left[-\frac{(r-\mu)^2}{2\eta^2}\right],
\qquad U_{\mathrm{hydr}}(r) = \sum_k [G_k(r)-G_k(r_h)] \quad (r \le r_h).
$$

The [parameter generator](openabc/forcefields/parameters/parse_smog_3spn2_explicit_ion_parameters.py)
converts the LAMMPS `gauss/cut` coefficients to OpenMM units. In LAMMPS
`real` units, $H$ is in kcal·Å/mol, so the width used to normalize the
amplitude must also be in Å. OpenMM uses nm for the center $\mu$ and width
$\eta$ when evaluating the exponential.

$$
\gamma = \frac{4.184\,H}{\sqrt{2\pi}\,\eta_{\text{Å}}},
\qquad \eta_{\text{Å}} = 10\,\eta_{\mathrm{nm}}.
$$

For the first Na⁺–phosphate Gaussian, $H = 3.15488$ kcal·Å/mol and
$\eta = 0.057$ nm give $\gamma = 9.238676$ kJ/mol. Using 0.057 in the
normalization instead of 0.57 would inflate the amplitude tenfold.

### Electrostatics

OpenABC passes $q_i/\sqrt{78}$ to PME for every particle. This scales the
charge product by $1/78$ for both the direct and reciprocal contributions.
OpenMM's default PME cutoff and Ewald error tolerance are unchanged.

Charged amino acid pairs and charged amino acid–phosphate pairs use a constant
relative dielectric of 78. For phosphate–phosphate pairs and ions interacting
with charged species, the dielectric varies with distance.

$$
\epsilon_D(r) = 41.6 + 36.4 \tanh\left(\frac{r-r_D}{\zeta}\right).
$$

The short-range correction uses the **original, unscaled charges** $q_i$ and
$q_j$ in units of the elementary charge. It subtracts the contribution already
included in PME. Here $k_e$ is the Coulomb constant in OpenMM units.
The default pair-specific cutoff gives

$$
U_{\mathrm{corr}}(r) = k_e \frac{q_i q_j}{r}
\left[\frac{1}{\epsilon_D(r)} - \frac{1}{78}\right]
\quad (r \le r_D + 10\zeta).
$$

Beyond that cutoff, only the PME contribution remains for electrostatics.
The pair parameters $r_D$ and $\zeta$ correspond to $r_{m\epsilon}$ and
$\sigma_\epsilon$ in Table 1 of [1].

#### Fixed dielectric correction cutoff (U3)

To use the 1APL LAMMPS `coul/diel 12.0` range, pass a fixed length when
adding the nonbonded forces to the system. Call this method only once.

```python
from openmm import unit

model.parse_all_exclusions()
model.add_all_vdwl_elec(dielectric_cutoff=1.2 * unit.nanometer)
```

The argument accepts a positive, finite scalar length. Omitting it or passing
`None` preserves the default cutoff for each pair, such as 2.45 nm for Na⁺–Cl⁻
and 1.186 nm for phosphate–phosphate. A fixed length replaces that cutoff
for every pair with a dielectric correction. The correction is unshifted
below the specified distance and zero at and above it, so there can be a
small energy discontinuity. LJ, hydration and PME retain their own cutoffs.

## DNA cross-stacking

Both ion models use `SMOG3SPN2Model.add_dna_cross_stackings()` (group 10).
The [LAMMPS implementation](https://github.com/ZhangGroup-MITChemistry/Explicit_Ion_Chromatin/blob/c38af2f2f090c66492af4340516f2c5b5eee9516/Code/example_lammps_src/pair_3spn2.cpp#L155-L248)
excludes same-strand base pairs whose atom tags differ by at most 10 from
cross-stacking. With consecutive residues and three beads per nucleotide,
this excludes separations of up to three residues. Separations of four or
more and interstrand pairs remain eligible.

The U1 fix retains explicit exclusions through two residues and masks the
third to keep each donor and acceptor within four explicit exclusions.
This changes cross-stacking in both the implicit and explicit models.
The separate base-pair force (group 9) and the legacy cross-stacking method
still use the two-residue rule.

## Validation summary

All ten [regression tests](tests/test_explicit_ion.py) passed locally on macOS
with OpenMM 8.4 using the CPU and Reference platforms. Run them from the
repository root in a Python environment with the OpenABC dependencies.

```sh
python -m unittest discover -s tests -p test_explicit_ion.py -v -b
```

| Check | What passed |
|---|---|
| PME configuration | Charge scaling for protein, DNA and ions, plus the default cutoff and Ewald tolerance |
| Fixed dielectric cutoff | Energies and forces on either side of 1.2 nm and 0.5 nm for Na⁺–phosphate, Na⁺–Cl⁻, Mg²⁺–ASP and Na⁺–Na⁺ |
| Cutoff boundary and PME | The fixed correction vanishes at the cutoff, the neighbor list covers all terms, and PME parameters stay unchanged |
| Cutoff input validation | Rejects missing or incompatible units, nonscalar values, nonpositive lengths and nonfinite lengths |
| LAMMPS coefficients | 20 hydration amplitudes and 6 charged protein–ion LJ cutoffs match the archived log |
| Parameter regeneration | All 34 regenerated rows match the packaged CSV numerically, with the same atom labels and missing values |
| Ion–protein pairs | Short-range energies and forces for Na⁺, Mg²⁺ and Cl⁻ paired with ARG and ASP |
| Ion–DNA and ion–ion pairs | Short-range energies and forces for 3 ion–phosphate and 6 ion–ion combinations |
| 1APL snapshot | 215 particle charges, 990 matching exclusions, the OpenMM short-range energy and the factor of 78 in PME energies and forces |
| 1APL cross-stacking | Both models give −77.71969 kJ/mol for group 10 and identical forces within tolerance. The previous rule gave −77.93060 kJ/mol. |

The 15 pair checks use coefficients from the [LAMMPS log](tests/check-explicit-ion/lammps-output/log.lammps.0)
to evaluate energies independently and estimate forces by finite differences.
The [1APL test](tests/check-explicit-ion/README.md) reads DNA types from the
LAMMPS data file because the second strand differs from the PDB. It evaluates
one saved frame without running MD.

Two additional [CPU checks](tests/test_dna_cross_stacking_mask.py) passed.
They compare the serialized mask with direct OpenMM exclusions using the
LAMMPS atom-tag rule and check the per-donor and per-acceptor exclusion counts.

```sh
PYTHONPATH=. python tests/test_dna_cross_stacking_mask.py -b \
  TestCrossStackingMask.test_cpu_energy_forces_and_serialization_match_explicit_lammps_rule \
  TestCrossStackingMask.test_explicit_exclusions_fit_gpu_and_cover_shared_particles
```

### Validation limits

The fixed cutoff reproduces the range of the archived LAMMPS correction.
The tests do not reproduce the legacy LAMMPS energy shift, establish
agreement of total energies and forces between engines or validate GPU execution.

## Reference

[1] Xingcheng Lin and Bin Zhang. “Explicit ion modeling predicts physicochemical
interactions for chromatin organization.” *eLife* 12, RP90073 (2024).
