# Explicit ions in the SMOG + 3SPN2 nucleosome model

[`SMOG3SPN2ExplicitIonModel`](openabc/forcefields/smog_3spn2_explicit_ion_model.py)
implements the explicit-ion model of Lin and Zhang [1] in OpenMM. It adds
Na⁺ (`NA`), Mg²⁺ (`MG`) and Cl⁻ (`CL`) to coarse-grained protein and DNA.
The model uses periodic electrostatics with explicit ions providing the screening.

Start with the [1APL CPU tutorial](tutorials/SMOG-3SPN2-explicit-ion/README.md)
to prepare the complex, add salt and verify the energy of saved frames.

For a periodic system, call `model.parse_all_exclusions()` before
`model.add_all_vdwl_elec()`. The latter adds both [nonbonded forces](openabc/forcefields/functional_terms/nonbonded_terms.py)
with the same excluded pairs. The separate `add_all_vdwl()` and `add_all_elec()`
methods are disabled for this model.

For proteins, choose [how to treat native pairs](#nonbonded-interactions-between-native-pairs-u5)
before calling `model.append_mol(protein)`.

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

## Optional reference comparisons

These options follow Xingcheng Lin's December 14, 2026 comparison report.
The default SMOG shadow search, nonbonded forces and PME settings are unchanged.

### PME tolerance and real-space cutoff (P4/P5)

Use a single call to add the nonbonded forces after setting up the periodic
System and exclusions. The example uses the report's settings for a 20 nm cube.

```python
from openmm import unit

model.add_all_vdwl_elec(
    dielectric_cutoff=1.2 * unit.nanometer,
    pme_ewald_tolerance=1e-6,
    pme_cutoff=4.5 * unit.nanometer,
)
```

Each option is independent. Omit either PME option to keep its OpenMM
default. The tolerance must be between 0 and 0.5, exclusive. Use a finite
positive length for the real-space cutoff and keep it within half the
smallest box dimension throughout the simulation. Changing the PME cutoff
can change the mesh, computational cost and numerical error.

### Native contacts from a LAMMPS list (U2)

Parse the protein before appending it to the model. Supply a list for
this protein and a mapping from local CA order to source atom IDs.

```python
from openabc.forcefields.parsers import SMOGParser

protein = SMOGParser.from_atomistic_pdb("protein.pdb", "ca.pdb", default_parse=False)
protein.parse_mol(native_pair_file="ca_pair_list.txt", native_atom_ids=ca_ids)
model.append_mol(protein)
```

Omit `native_atom_ids` for IDs 1 through N in CA order. Import replaces
the shadow search. The parser applies no additional `bonded_energy_scale`
to the imported contacts.

Use shifted USER-SMOG rows of the form `id1 id2 ca epsilon mu sigma a cutoff`
in LAMMPS real units. The [importer](openabc/utils/lammps.py) converts
lengths from Å to nm, sets `epsilon_G = 4.184 * epsilon` and uses
`alpha_G = 4.184 * epsilon * a / 10**12` in kJ/mol nm¹². The existing
Gaussian potential requires an explicit cutoff of `mu + 6*sigma`.
Unknown IDs, self-pairs, duplicates and incompatible cutoffs raise errors.

### Nonbonded interactions between native pairs (U5)

`SMOGParser.parse_mol()` uses `exclude_native_pairs` to decide whether
protein native contacts also receive ordinary nonbonded interactions.
This choice applies to both shadow contacts and imported lists. In either
case, `model.add_native_pairs()` adds the same Gaussian native potential
(group 4).

| `exclude_native_pairs` | Protein LJ (group 11) and electrostatics (group 12) |
|---|---|
| `True` (default) | Exclude each native pair from both interactions. |
| `False` | Allow both interactions alongside the native potential, subject to the other exclusions. |

The independent `exclude12`, `exclude13` and `exclude14` settings still
apply. All three default to `True`, so a pair separated by one, two or
three bonds stays excluded even with `exclude_native_pairs=False`.

Xingcheng Lin's 1APL reference comparison used `False` to retain the
ordinary interactions alongside native contacts. To use that convention
with a LAMMPS list, replace the parsing step above with

```python
protein.parse_mol(
    native_pair_file="ca_pair_list.txt",
    native_atom_ids=ca_ids,
    exclude_native_pairs=False,
)
```

For shadow contacts, use `protein.parse_mol(exclude_native_pairs=False)`.
If the protein is already parsed, call
`protein.parse_exclusions(exclude_native_pairs=False)` before appending it
to the model. Pass any custom `exclude12`, `exclude13` and `exclude14`
values again when rebuilding exclusions.

`parse_mol(get_native_pairs=False)` skips the shadow search and preserves
any existing contacts, including manually assigned or imported pairs.
On a fresh parser created with `default_parse=False`, it leaves the protein
without native contacts. In both cases, the parser rebuilds exclusions
using the current call's `exclude_native_pairs` and bonded exclusion flags.

### Frame import and energy reporting (U9, U10)

```python
from openabc.utils.lammps import read_lammps_dump
from openabc.forcefields.explicit_ion_analysis import ExplicitIonEnergy

analysis = ExplicitIonEnergy(model.system, platform="CPU", properties={"Threads": "1"})
print(analysis.pme_settings())
for step, xyz, box in read_lammps_dump("frames.dump", atom_ids, bonds=bonds):
    energy = analysis.evaluate(xyz, box)
    print(step, energy["lj_hydration"], energy["full_electrostatics"], energy["nonbonded_total"])
```

Use the original text dump with periodic orthogonal boxes and unscaled
`x y z` or `xu yu zu` columns in Å. Provide the entire system's LAMMPS
`atom_ids` in OpenMM particle order. The reader validates IDs in every
frame and returns float64 coordinates and box vectors in nm. Optional
`bonds` are pairs of zero-based OpenMM indices for reconstructing whole
solutes. Use topology bonds shorter than half a box along each axis.
Reconstruction only affects imported frames.

The [evaluator](openabc/forcefields/explicit_ion_analysis.py) copies the
two nonbonded forces into a separate Context. Rebuild it after changing
force parameters. It reports kJ/mol and exposes the diagnostic PME grid,
Ewald splitting parameter, tolerance and cutoff via `pme_settings()`.

| Quantity | Definition |
|---|---|
| `raw_short_range` | `lj + hydration + elec_corr` (default group 11) |
| `pme` | Direct and reciprocal PME baseline (default group 12) |
| `lj_hydration` | `raw_short_range - elec_corr` |
| `full_electrostatics` | `pme + elec_corr` |
| `nonbonded_total` | `lj_hydration + full_electrostatics` |

These sums overlap. Count the correction once. For a broader LAMMPS vdW
comparison, keep other contributions such as native contacts and DNA
interactions in their original categories and remove only `elec_corr`
from the raw vdW sum. The evaluator excludes those other forces.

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

All 25 tests in the [model](tests/test_explicit_ion.py),
[reference tool](tests/test_explicit_ion_reference.py) and
[integration](tests/test_explicit_ion_integration.py) suites passed locally
on macOS with OpenMM 8.4 using CPU and Reference. Run them from the
repository root in a Python environment with the OpenABC dependencies.

```sh
python -m unittest discover -s tests -p 'test_explicit_ion*.py' -v -b
```

| Check | What passed |
|---|---|
| PME options | Independent settings and input checks. At tolerance 1e-6, a neutral pair with 2.0 and 2.5 nm cutoffs agreed within 2e-5 kJ/mol and 2e-5 kJ/mol/nm on CPU and Reference |
| Energy reporting | Reconstructed the original nonbonded energy, including reciprocal PME. System XML and forces stayed unchanged |
| Frame import and PBC | Shuffled IDs, text precision, changing boxes, bonded reconstruction, charged exceptions and periodic DNA base-pair and cross-stacking energies and forces |
| Native contacts | Mapping, exclusions, parameter conversions and finite-difference forces under compression, at equilibrium and around the cutoff |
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

An additional [native contact check](tests/check-explicit-ion/README.md#optional-native-contact-check)
used the public 111-contact list and the saved frame. The native energy
was −354.4397314623 kJ/mol. The largest force component difference from
finite differences of the USER-SMOG expression was 5.33e-8 kJ/mol/nm.

### Combined 1APL check

The [combined check](tests/check-explicit-ion/README.md#combined-1apl-check)
used the 215-particle snapshot, the public 111-contact list, a 1.2 nm
dielectric cutoff, a 4.5 nm PME cutoff and a PME tolerance of 1e-6.
The results below use the default `exclude_native_pairs=True`. The
short-range force and PME had the same 989 exclusions. With the same
setting, the default shadow contacts give 990 exclusions.

| Quantity | OpenMM Reference (kJ/mol) |
|---|---:|
| LJ and hydration | 11.160053 |
| Dielectric correction, already included in full electrostatics | −3.606922 |
| Full electrostatics | 28.529067 |
| Nonbonded total, groups 11 and 12 | 39.689120 |
| Total potential energy, groups 1–12 | −1412.584050 |

The single-thread CPU total differed by 7.86e-6 kJ/mol. Across all 645
Cartesian force components the largest CPU difference from Reference was
4.34e-4 kJ/mol/nm. On Reference, central differences on one component
each for protein, DNA and sodium agreed within 1e-5 kJ/mol/nm.

Separately, using the default settings on this frame gave byte-identical
System XML and identical Reference potential energy and forces compared
with the version before these optional tools (commit `5c86930`).

### OpenMM and LAMMPS on the same frame

A [separate CPU comparison](tests/check-explicit-ion/README.md#cpu-comparison-with-lammps)
used the public protein strengths and `exclude_native_pairs=False` on the
215-particle snapshot. OpenMM gave −334.522437 kcal/mol and LAMMPS with
PPPM 1e-7 gave −334.529464 kcal/mol. The difference of +0.007027 kcal/mol
was predominantly electrostatic. The comparison uses different settings
from the default regression above.

### Validation limits

The public list has 111 contacts with ε about 3.75 kJ/mol. It shares 104
contacts with the 112 generated locally by the default shadow search.
The December report used 112 contacts with ε of 2.5 kJ/mol in a different
1,179-particle system. Its original list and 32 frames were unavailable
for this check. Matching contact counts alone cannot establish identity.

The fixed cutoff reproduces the range of the archived LAMMPS correction.
OpenABC does not reproduce the legacy LAMMPS energy shift. The single-frame
comparison does not establish cross-engine force agreement, trajectory
agreement or GPU behavior.

## Reference

[1] Xingcheng Lin and Bin Zhang. “Explicit ion modeling predicts physicochemical
interactions for chromatin organization.” *eLife* 12, RP90073 (2024).
