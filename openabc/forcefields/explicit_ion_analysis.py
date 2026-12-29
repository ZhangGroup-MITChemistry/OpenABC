"""Single-point diagnostics for SMOG + 3SPN2 explicit ions."""

from copy import deepcopy

try:
    import openmm as mm
    from openmm import unit
except ImportError:
    import simtk.openmm as mm
    from simtk import unit

from .functional_terms.nonbonded_terms import _ION_SR_SUM


class ExplicitIonEnergy:
    """Evaluate the two forces from add_all_vdwl_elec in an independent Context.

    Construct once per System, after setting all force parameters. Changes to
    the source System or a running Context are not propagated. Other forces,
    including native pairs and DNA hydrogen bonds, are outside this breakdown.
    """

    _terms = {'lj': 'vdwl', 'hydration': 'hydr1+hydr2', 'elec_corr': 'elec_corr'}

    def __init__(self, system, platform='Reference', properties=None):
        forces = system.getForces()
        sr = [f for f in forces if isinstance(f, mm.CustomNonbondedForce)
              and f'energy={_ION_SR_SUM};' in f.getEnergyFunction()]
        pme = [f for f in forces if isinstance(f, mm.NonbondedForce)
               and f.getNonbondedMethod() == mm.NonbondedForce.PME]
        if len(sr) != 1 or len(pme) != 1:
            raise ValueError('Expected one explicit-ion short-range force and one PME force')

        diagnostic = mm.System()
        self._box = system.getDefaultPeriodicBoxVectors()
        diagnostic.setDefaultPeriodicBoxVectors(*self._box)
        for i in range(system.getNumParticles()):
            diagnostic.addParticle(system.getParticleMass(i))
        for group, term in enumerate(self._terms.values()):
            force = deepcopy(sr[0])
            force.setEnergyFunction(force.getEnergyFunction().replace(_ION_SR_SUM, term, 1))
            force.setForceGroup(group)
            diagnostic.addForce(force)
        baseline = deepcopy(pme[0])
        baseline.setForceGroup(len(self._terms))
        baseline.setReciprocalSpaceForceGroup(-1)
        diagnostic.addForce(baseline)
        self._context = mm.Context(diagnostic, mm.VerletIntegrator(0.001),
                                   mm.Platform.getPlatformByName(platform), properties or {})

    def pme_settings(self):
        """Return the PME settings used by the diagnostic Context."""
        force = self._context.getSystem().getForce(len(self._terms))
        alpha, nx, ny, nz = force.getPMEParametersInContext(self._context)
        return dict(cutoff_nm=force.getCutoffDistance().value_in_unit(unit.nanometer),
                    ewald_tolerance=force.getEwaldErrorTolerance(),
                    alpha_per_nm=alpha, grid=(nx, ny, nz))

    def evaluate(self, positions, box_vectors=None):
        """Return component energies and overlapping sums in kJ/mol.

        Positions and box vectors use nm unless supplied as OpenMM quantities.
        Omit box_vectors to use the source System's default box for this frame.
        """
        self._context.setPeriodicBoxVectors(*(self._box if box_vectors is None else box_vectors))
        self._context.setPositions(positions)
        values = {}
        for group, name in enumerate((*self._terms, 'pme')):
            state = self._context.getState(getEnergy=True, groups={group})
            values[name] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        values['lj_hydration'] = values['lj'] + values['hydration']
        values['raw_short_range'] = values['lj_hydration'] + values['elec_corr']
        values['full_electrostatics'] = values['pme'] + values['elec_corr']
        values['nonbonded_total'] = values['lj_hydration'] + values['full_electrostatics']
        return values
