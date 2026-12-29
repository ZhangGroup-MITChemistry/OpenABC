"""Compare masked cross-stacking with direct OpenMM exclusions from LAMMPS atom tags."""
from collections import Counter
import unittest

import numpy as np
import pandas as pd
try:
    import openmm as mm
    from openmm import unit
except ImportError:
    import simtk.openmm as mm
    import simtk.unit as unit

from openabc.forcefields import functional_terms
from openabc.forcefields.smog_3spn2_model import SMOG3SPN2Model


class TestCrossStackingMask(unittest.TestCase):
    def setUp(self):
        rows = []
        # The central A/C has six complementary neighbors within three residues.
        # Reusing chain label A checks that appended strands remain independent.
        for molecule, (chain, sequence) in enumerate([
                ('A', 'TTTTATTTT'), ('B', 'GGGGCGGGG'), ('A', 'TTTTATTTT')]):
            for residue, base in enumerate(sequence, 1):
                for name in ['P', 'S', base]:
                    rows.append(dict(chainID=chain, resSeq=residue, resname='D'+base,
                                     name=name, molecule=molecule))
        self.atoms = pd.DataFrame(rows)
        self.model = SMOG3SPN2Model()
        self.model.atoms = self.atoms
        self.model.use_pbc = False
        self.model.system = self.empty_system()
        self.model.add_dna_cross_stackings()
        self.reference = self.empty_system()
        for masked in self.model.system.getForces():
            # Independent oracle: original functional form and LAMMPS atom tags.
            force = functional_terms.dna_3spn2_cross_stacking_term(False)
            for d in range(masked.getNumDonors()):
                a, b, c, params = masked.getDonorParameters(d)
                force.addDonor(a, b, c, params[:5])
            for a in range(masked.getNumAcceptors()):
                i, j, k, params = masked.getAcceptorParameters(a)
                force.addAcceptor(i, j, k, params[:7])
            for d in range(force.getNumDonors()):
                i = force.getDonorParameters(d)[0]
                for a in range(force.getNumAcceptors()):
                    j = force.getAcceptorParameters(a)[0]
                    if self.atoms.iloc[i].molecule == self.atoms.iloc[j].molecule and abs(i-j) <= 10:
                        force.addExclusion(d, a)
            self.reference.addForce(force)
        self.positions = np.random.RandomState(314).uniform(0.1, 1.3, (3, len(rows), 3))

    def empty_system(self):
        system = mm.System()
        for _ in self.atoms.index:
            system.addParticle(1.0)
        return system

    @staticmethod
    def max_exclusions(force):
        pairs = [force.getExclusionParticles(i) for i in range(force.getNumExclusions())]
        return max([0] + list(Counter(d for d, a in pairs).values())
                   + list(Counter(a for d, a in pairs).values()))

    def evaluate(self, system, platform_name):
        integrator = mm.VerletIntegrator(0.001)
        platform = mm.Platform.getPlatformByName(platform_name)
        properties = {'Threads': '1'} if platform_name == 'CPU' else {}
        if platform_name in ['CUDA', 'OpenCL']:
            properties['Precision'] = 'mixed'
        try:
            context = mm.Context(system, integrator, platform, properties)
        except Exception as exc:
            unavailable = ['No OpenCL platforms', 'No OpenCL devices', 'No compatible OpenCL platform', 'CL_PLATFORM_NOT_FOUND',
                           'CUDA_ERROR_NO_DEVICE', 'no CUDA-capable device']
            if platform_name in ['CUDA', 'OpenCL'] and any(s in str(exc) for s in unavailable):
                self.skipTest(str(exc))
            raise
        energies, forces = [], []
        for xyz in self.positions:
            context.setPositions(xyz * unit.nanometer)
            state = context.getState(getEnergy=True, getForces=True)
            energies.append(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
            forces.append(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
        del context, integrator
        return np.array(energies), np.array(forces)

    def test_explicit_exclusions_fit_gpu_and_cover_shared_particles(self):
        self.assertGreater(max(self.max_exclusions(f) for f in self.reference.getForces()), 4)
        for force in self.model.system.getForces():
            self.assertLessEqual(self.max_exclusions(force), 4)
            excluded = {tuple(force.getExclusionParticles(i)) for i in range(force.getNumExclusions())}
            for d in range(force.getNumDonors()):
                donors = set(force.getDonorParameters(d)[:3])
                for a in range(force.getNumAcceptors()):
                    if donors.intersection(force.getAcceptorParameters(a)[:3]):
                        self.assertIn((d, a), excluded)

    def test_cpu_energy_forces_and_serialization_match_explicit_lammps_rule(self):
        expected_e, expected_f = self.evaluate(self.reference, 'CPU')
        self.assertTrue(np.any(np.abs(expected_e) > 1e-6))
        restored = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(self.model.system))
        actual_e, actual_f = self.evaluate(restored, 'CPU')
        np.testing.assert_allclose(actual_e, expected_e, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(actual_f, expected_f, rtol=1e-12, atol=1e-9)

    def check_accelerator(self, platform):
        names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
        if platform not in names:
            self.skipTest(platform + ' platform unavailable')
        expected_e, expected_f = self.evaluate(self.reference, 'CPU')
        actual_e, actual_f = self.evaluate(self.model.system, platform)
        np.testing.assert_allclose(actual_e, expected_e, rtol=2e-5, atol=1e-5)
        np.testing.assert_allclose(actual_f, expected_f, rtol=2e-4, atol=2e-4)

    def test_cuda_matches_cpu_reference(self):
        self.check_accelerator('CUDA')

    def test_opencl_matches_cpu_reference(self):
        self.check_accelerator('OpenCL')


if __name__ == '__main__':
    unittest.main(verbosity=2)
