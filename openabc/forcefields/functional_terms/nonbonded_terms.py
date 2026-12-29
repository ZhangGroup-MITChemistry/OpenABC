import numpy as np
import pandas as pd
try:
    import openmm as mm
    import openmm.unit as unit
except ImportError:
    import simtk.openmm as mm
    import simtk.unit as unit
from openabc.lib import NA, kB, EC, VEP, _amino_acids, _dna_nucleotides, _kcal_to_kj
import math
from numbers import Real
import sys
import os

"""
Note addGlobalParameter can automatically convert the values to the correct unit. 
Be careful that addGlobalParameter sets global parameters that is used by all the forces in the system. 
Important: for Discrete2DFunction, if the 2d matrix is symmetric, then flatten in order 'F' or 'C' is equivalent.
Start from version 1.0.7, for consistency, the 2d matrix is flattened in order 'F'.
"""

__location__ = os.path.dirname(os.path.abspath(__file__))

_dna_3spn2_atom_names = ['P', 'S', 'A', 'T', 'C', 'G']

def moff_mrg_contact_term(atom_types, df_exclusions, use_pbc, alpha_map, epsilon_map, eta=0.7 / unit.angstrom, 
                          r0=8.0 * unit.angstrom, cutoff=2.0 * unit.nanometer, force_group=5):
    """
    MOFF+MRG model nonbonded contact term.
    """
    eta_value = eta.value_in_unit(unit.nanometer**-1)
    r0_value = r0.value_in_unit(unit.nanometer)
    cutoff_value = cutoff.value_in_unit(unit.nanometer)
    contacts = mm.CustomNonbondedForce(f'''energy;
               energy=(energy1+energy2-offset1-offset2)*step({cutoff_value}-r);
               energy1=alpha_con/(r^12);
               energy2=-0.5*epsilon_con*(1+tanh({eta_value}*({r0_value}-r)));
               offset1=alpha_con/({cutoff_value}^12);
               offset2=-0.5*epsilon_con*(1+tanh({eta_value}*({r0_value}-{cutoff_value})));
               alpha_con=alpha_con_map(atom_type1, atom_type2);
               epsilon_con=epsilon_con_map(atom_type1, atom_type2);
               ''')
    n_atom_types = alpha_map.shape[0]
    # alpha_map and epsilon_map are symmetric
    discrete_2d_alpha_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types, 
        alpha_map.flatten(order='F').tolist(),
    )
    discrete_2d_epsilon_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types, 
        epsilon_map.flatten(order='F').tolist(),
    )
    contacts.addTabulatedFunction('alpha_con_map', discrete_2d_alpha_map)
    contacts.addTabulatedFunction('epsilon_con_map', discrete_2d_epsilon_map)
    contacts.addPerParticleParameter('atom_type')
    for each in atom_types:
        contacts.addParticle([each])
    for _, row in df_exclusions.iterrows():
        contacts.addExclusion(int(row['a1']), int(row['a2']))
    if use_pbc:
        contacts.setNonbondedMethod(contacts.CutoffPeriodic)
    else:
        contacts.setNonbondedMethod(contacts.CutoffNonPeriodic)
    contacts.setCutoffDistance(cutoff)
    contacts.setForceGroup(force_group)
    return contacts


def ashbaugh_hatch_term(atom_types, df_exclusions, use_pbc, epsilon, sigma_ah_map, lambda_ah_map, force_group=2):
    """
    Ashbaugh-Hatch potential. 
    The cutoff is 4*sigma_ah. 
    """
    lj_at_cutoff = 4 * epsilon * ((1 / 4)**12 - (1 / 4)**6)
    contacts = mm.CustomNonbondedForce(f'''energy;
               energy=(f1+f2-offset)*step(4*sigma_ah-r);
               offset=lambda_ah*{lj_at_cutoff};
               f1=(lj+(1-lambda_ah)*{epsilon})*step(2^(1/6)*sigma_ah-r);
               f2=lambda_ah*lj*step(r-2^(1/6)*sigma_ah);
               lj=4*{epsilon}*((sigma_ah/r)^12-(sigma_ah/r)^6);
               sigma_ah=sigma_ah_map(atom_type1, atom_type2);
               lambda_ah=lambda_ah_map(atom_type1, atom_type2);
               ''')
    n_atom_types = sigma_ah_map.shape[0]
    # sigma_ah_map and lambda_ah_map are symmetric
    discrete_2d_sigma_ah_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types, 
        sigma_ah_map.flatten(order='F').tolist(),
    )
    discrete_2d_lambda_ah_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types, 
        lambda_ah_map.flatten(order='F').tolist(),
    )
    contacts.addTabulatedFunction('sigma_ah_map', discrete_2d_sigma_ah_map)
    contacts.addTabulatedFunction('lambda_ah_map', discrete_2d_lambda_ah_map)
    contacts.addPerParticleParameter('atom_type')
    for each in atom_types:
        contacts.addParticle([each])
    for _, row in df_exclusions.iterrows():
        contacts.addExclusion(int(row['a1']), int(row['a2']))
    if use_pbc:
        contacts.setNonbondedMethod(contacts.CutoffPeriodic)
    else:
        contacts.setNonbondedMethod(contacts.CutoffNonPeriodic)
    contacts.setCutoffDistance(4 * np.amax(sigma_ah_map))
    contacts.setForceGroup(force_group)
    return contacts


def ashbaugh_hatch_cutoff_term(atom_types, df_exclusions, use_pbc, epsilon, 
                               sigma_ah_map, lambda_ah_map, cutoff=2.0 * unit.nanometer, 
                               force_group=2):
    """
    Ashbaugh-Hatch potential with cutoff as an input parameter. 
    """
    cutoff_value = cutoff.value_in_unit(unit.nanometer)
    contacts = mm.CustomNonbondedForce(f'''energy;
               energy=(f1+f2-offset)*step(4*sigma_ah-r);
               offset=lambda_ah*lj_at_cutoff;
               lj_at_cutoff=4*{epsilon}*((sigma_ah/{cutoff_value})^12-(sigma_ah/{cutoff_value})^6);
               f1=(lj+(1-lambda_ah)*{epsilon})*step(2^(1/6)*sigma_ah-r);
               f2=lambda_ah*lj*step(r-2^(1/6)*sigma_ah);
               lj=4*{epsilon}*((sigma_ah/r)^12-(sigma_ah/r)^6);
               sigma_ah=sigma_ah_map(atom_type1, atom_type2);
               lambda_ah=lambda_ah_map(atom_type1, atom_type2);
               ''')
    n_atom_types = sigma_ah_map.shape[0]
    # sigma_ah_map and lambda_ah_map are symmetric
    discrete_2d_sigma_ah_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types, 
        sigma_ah_map.flatten(order='F').tolist(),
    )
    discrete_2d_lambda_ah_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types, 
        lambda_ah_map.flatten(order='F').tolist(),
    )
    contacts.addTabulatedFunction('sigma_ah_map', discrete_2d_sigma_ah_map)
    contacts.addTabulatedFunction('lambda_ah_map', discrete_2d_lambda_ah_map)
    contacts.addPerParticleParameter('atom_type')
    for each in atom_types:
        contacts.addParticle([each])
    for _, row in df_exclusions.iterrows():
        contacts.addExclusion(int(row['a1']), int(row['a2']))
    if use_pbc:
        contacts.setNonbondedMethod(contacts.CutoffPeriodic)
    else:
        contacts.setNonbondedMethod(contacts.CutoffNonPeriodic)
    contacts.setCutoffDistance(cutoff)
    contacts.setForceGroup(force_group)
    return contacts


def ddd_dh_elec_term(charges, df_exclusions, use_pbc, salt_conc=150.0 * unit.millimolar, 
                     temperature=300.0 * unit.kelvin, cutoff=4.0 * unit.nanometer, force_group=6):
    """
    Debye-Huckel potential with a distance-dependent dielectric.
    """
    alpha = NA * EC**2 / (4 * np.pi * VEP)
    gamma = VEP * kB * temperature / (2.0 * NA * salt_conc * EC**2)
    # use a distance-dependent relative permittivity (dielectric)
    dielectric_water = 78.4
    A = -8.5525
    kappa = 7.7839
    B = dielectric_water - A
    zeta = 0.03627
    cutoff_value = cutoff.value_in_unit(unit.nanometer)
    alpha_value = alpha.value_in_unit(unit.kilojoule_per_mole * unit.nanometer)
    gamma_value = gamma.value_in_unit(unit.nanometer**2)
    dielectric_at_cutoff = A + B / (1 + kappa * math.exp(-zeta * B * cutoff_value))
    ldby_at_cutoff = (dielectric_at_cutoff * gamma_value)**0.5
    elec = mm.CustomNonbondedForce(f'''energy;
           energy=q1*q2*{alpha_value}*((exp(-r/ldby)/r)-offset)*step({cutoff_value}-r)/dielectric;
           offset={math.exp(-cutoff_value / ldby_at_cutoff) / cutoff_value};
           ldby=(dielectric*{gamma_value})^0.5;
           dielectric={A}+{B}/(1+{kappa}*exp(-{zeta}*{B}*r));
           ''')
    elec.addPerParticleParameter('q')
    for q in charges:
        elec.addParticle([q])
    for _, row in df_exclusions.iterrows():
        elec.addExclusion(int(row['a1']), int(row['a2']))
    if use_pbc:
        elec.setNonbondedMethod(elec.CutoffPeriodic)
    else:
        elec.setNonbondedMethod(elec.CutoffNonPeriodic)
    elec.setCutoffDistance(cutoff)
    elec.setForceGroup(force_group)
    return elec
    

def ddd_dh_elec_switch_term(charges, df_exclusions, use_pbc, salt_conc=150.0 * unit.millimolar, 
                            temperature=300.0 * unit.kelvin, cutoff1=1.2 * unit.nanometer, cutoff2=1.5 * unit.nanometer, 
                            switch_coeff=[1, 0, 0, -10, 15, -6], force_group=6):
    """
    Debye-Huckel potential with a distance-dependent dielectric and a switch function. 
    The switch function value changes from 1 to 0 smoothly as distance r changes from cutoff1 to cutoff2. 
    To make sure the switch function works properly, the zeroth order coefficient has to be 1, and the sum of all the coefficients in switch_coeff has to be 0. 
    """
    alpha = NA * EC**2 / (4 * np.pi * VEP)
    gamma = VEP * kB * temperature / (2.0 * NA * salt_conc * EC**2)
    # use a distance-dependent relative permittivity (dielectric)
    dielectric_water = 78.4
    A = -8.5525
    kappa = 7.7839
    B = dielectric_water - A
    zeta = 0.03627
    alpha_value = alpha.value_in_unit(unit.kilojoule_per_mole * unit.nanometer)
    cutoff1_value = cutoff1.value_in_unit(unit.nanometer)
    cutoff2_value = cutoff2.value_in_unit(unit.nanometer)
    gamma_value = gamma.value_in_unit(unit.nanometer**2)
    assert switch_coeff[0] == 1
    assert np.sum(np.array(switch_coeff)) == 0
    switch_term_list = []
    for i in range(len(switch_coeff)):
        if i == 0:
            switch_term_list.append(f'{switch_coeff[i]}')
        else:
            switch_term_list.append(f'({switch_coeff[i]}*((r-{cutoff1_value})/({cutoff2_value}-{cutoff1_value}))^{i})')
    switch_term_string = '+'.join(switch_term_list)
    elec = mm.CustomNonbondedForce(f'''energy;
           energy=q1*q2*{alpha_value}*exp(-r/ldby)*switch/(dielectric*r);
           switch=({switch_term_string})*step(r-{cutoff1_value})*step({cutoff2_value}-r)+step({cutoff1_value}-r);
           ldby=(dielectric*{gamma_value})^0.5;
           dielectric={A}+{B}/(1+{kappa}*exp(-{zeta}*{B}*r));
           ''')
    elec.addPerParticleParameter('q')
    for q in charges:
        elec.addParticle([q])
    for _, row in df_exclusions.iterrows():
        elec.addExclusion(int(row['a1']), int(row['a2']))
    if use_pbc:
        elec.setNonbondedMethod(elec.CutoffPeriodic)
    else:
        elec.setNonbondedMethod(elec.CutoffNonPeriodic)
    elec.setCutoffDistance(cutoff2)
    elec.setForceGroup(force_group)
    return elec


def dh_elec_term(charges, df_exclusions, use_pbc, ldby=1 * unit.nanometer, dielectric_water=80.0, 
                 cutoff=3.5 * unit.nanometer, force_group=3):
    """
    Debye-Huckel potential with a constant dielectric. 
    
    Parameters
    ----------
    charges : sequence-like
        Atom charges. 
    
    df_exclusions : pd.DataFrame
        Nonbonded exclusions. 
    
    use_pbc : bool
        Whether to use PBC. 
    
    ldby : Quantity
        Debye length. 
    
    dielectric_water : float or int
        Water dielectric constant. 
    
    cutoff : Quantity
        Cutoff distance. 
    
    force_group : int
        Force group. 
    
    returns
    -------
    elec : Force
        Electrostatic interaction force. 
    
    """
    alpha = NA * EC**2 / (4 * np.pi * VEP)
    ldby_value = ldby.value_in_unit(unit.nanometer)
    alpha_value = alpha.value_in_unit(unit.kilojoule_per_mole * unit.nanometer)
    cutoff_value = cutoff.value_in_unit(unit.nanometer)
    elec = mm.CustomNonbondedForce(f'''energy;
           energy=q1*q2*{alpha_value}*((exp(-r/{ldby_value})/r)-offset)*step({cutoff_value}-r)/{dielectric_water};
           offset={math.exp(-cutoff_value / ldby_value) / cutoff_value};
           ''')
    elec.addPerParticleParameter('q')
    for q in charges:
        elec.addParticle([q])
    for _, row in df_exclusions.iterrows():
        elec.addExclusion(int(row['a1']), int(row['a2']))
    if use_pbc:
        elec.setNonbondedMethod(elec.CutoffPeriodic)
    else:
        elec.setNonbondedMethod(elec.CutoffNonPeriodic)
    elec.setCutoffDistance(cutoff)
    elec.setForceGroup(force_group)
    return elec


def wang_frenkel_term(atom_types, df_exclusions, use_pbc, epsilon_wf_map, sigma_wf_map, mu_wf_map, nu_wf_map=1, 
                      cutoff_to_sigma_ratio=3, force_group=3):
    """
    Wang-Fenkel potential term. 
    
    Parameters
    ----------
    atom_types : sequence-like
        Atom types. 
    
    df_exclusions : pd.DataFrame
        Nonbonded exclusions. 
    
    use_pbc : bool
        Whether to use PBC. 
    
    epsilon_wf_map : 2d sequence-like
        Matrix of epsilon parameter. 
    
    sigma_wf_map : 2d sequence-like
        Matrix of sigma parameter. 
    
    mu_wf_map : 2d sequence-like
        Matrix of mu parameter. 
    
    nu_wf_map : float or int or 2d sequence-like
        Matrix of nu parameter. 
        If this variable is float or int, then it means all the pairs have the same nu value. 
    
    cutoff_to_sigma_ratio : float or int
        The ratio of cutoff to sigma. 
    
    force_group : int
        Force group.
    
    """
    contacts = mm.CustomNonbondedForce(f'''energy;
               energy=epsilon_wf*alpha_wf*g1*g2*step({cutoff_to_sigma_ratio}*sigma_wf-r);
               g1=(sigma_wf/r)^(2*mu_wf)-1;
               g2=(({cutoff_to_sigma_ratio}*sigma_wf/r)^(2*mu_wf)-1)^(2*nu_wf);
               alpha_wf=2*nu_wf*f1*((f2/(2*nu_wf*(f1-1)))^f2);
               f1={cutoff_to_sigma_ratio}^(2*mu_wf);
               f2=2*nu_wf+1;
               epsilon_wf=epsilon_wf_map(atom_type1, atom_type2);
               sigma_wf=sigma_wf_map(atom_type1, atom_type2);
               mu_wf=mu_wf_map(atom_type1, atom_type2);
               nu_wf=nu_wf_map(atom_type1, atom_type2);
               ''')
    n_atom_types = epsilon_wf_map.shape[0]
    # epsilon_wf_map, sigma_wf_map, mu_wf_map, and nu_wf_map are symmetric
    discrete_2d_epsilon_wf_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types,
        epsilon_wf_map.flatten(order='F').tolist(),
    )
    discrete_2d_sigma_wf_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types, 
        sigma_wf_map.flatten(order='F').tolist(),
    )
    discrete_2d_mu_wf_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types,
        mu_wf_map.flatten(order='F').tolist(),
    )
    if (isinstance(nu_wf_map, int)) or (isinstance(nu_wf_map, float)):
        nu_wf_map = np.full((n_atom_types, n_atom_types), nu_wf_map)
    discrete_2d_nu_wf_map = mm.Discrete2DFunction(
        n_atom_types,
        n_atom_types,
        nu_wf_map.flatten(order='F').tolist(),
    )
    contacts.addTabulatedFunction('epsilon_wf_map', discrete_2d_epsilon_wf_map)
    contacts.addTabulatedFunction('sigma_wf_map', discrete_2d_sigma_wf_map)
    contacts.addTabulatedFunction('mu_wf_map', discrete_2d_mu_wf_map)
    contacts.addTabulatedFunction('nu_wf_map', discrete_2d_nu_wf_map)
    contacts.addPerParticleParameter('atom_type')
    for each in atom_types:
        contacts.addParticle([each])
    for _, row in df_exclusions.iterrows():
        contacts.addExclusion(int(row['a1']), int(row['a2']))
    if use_pbc:
        contacts.setNonbondedMethod(contacts.CutoffPeriodic)
    else:
        contacts.setNonbondedMethod(contacts.CutoffNonPeriodic)
    contacts.setCutoffDistance(cutoff_to_sigma_ratio * np.amax(sigma_wf_map))
    contacts.setForceGroup(force_group)
    return contacts
    

def all_smog_MJ_3spn2_term(mol, param_PP_MJ, cutoff_PD=1.425 * unit.nanometer, force_group=11):
    """
    Combine all the SMOG (MJ potential for protein-protein nonbonded pairs) and 3SPN2 nonbonded interactions into one force.
    CG atom type 0-19 for amino acids.
    CG atom type 20-25 for DNA atoms. 
    Many parameters are saved as attributes of mol. 
        
    """
    vdwl = mm.CustomNonbondedForce('''energy;
           energy=4*epsilon*((sigma/r)^12-(sigma/r)^6-offset)*step(cutoff-r);
           offset=(sigma/cutoff)^12-(sigma/cutoff)^6;
           epsilon=epsilon_map(atom_type1, atom_type2);
           sigma=sigma_map(atom_type1, atom_type2);
           cutoff=cutoff_map(atom_type1, atom_type2)''')
    n_atom_types = len(_amino_acids) + len(_dna_3spn2_atom_names)
    epsilon_map = np.zeros((n_atom_types, n_atom_types))
    sigma_map = np.zeros((n_atom_types, n_atom_types))
    cutoff_map = np.zeros((n_atom_types, n_atom_types))
    # add protein-protein interactions
    for _, row in param_PP_MJ.iterrows():
        atom_type1, atom_type2 = row['atom_type1'], row['atom_type2']
        i = _amino_acids.index(atom_type1)
        j = _amino_acids.index(atom_type2)
        epsilon_map[i, j] = row['epsilon (kj/mol)']
        epsilon_map[j, i] = epsilon_map[i, j]
        sigma_map[i, j] = row['sigma (nm)']
        sigma_map[j, i] = sigma_map[i, j]
        cutoff_map[i, j] = row['cutoff_LJ (nm)']
        cutoff_map[j, i] = cutoff_map[i, j]
    # add DNA-DNA interactions
    param_DD = mol.particle_definition[mol.particle_definition['DNA'] == mol.dna_type].copy()
    param_DD.index = param_DD['name'] # rearrange to make sure the row order is based on dna_atom_names
    param_DD = param_DD.loc[_dna_3spn2_atom_names]
    param_DD.index = list(range(len(param_DD.index)))
    for i1 in range(len(_dna_3spn2_atom_names)):
        for j1 in range(i1, len(_dna_3spn2_atom_names)):
            i = i1 + len(_amino_acids)
            j = j1 + len(_amino_acids)
            epsilon_i = param_DD.loc[i1, 'epsilon']
            epsilon_j = param_DD.loc[j1, 'epsilon']
            epsilon_map[i, j] = (epsilon_i * epsilon_j)**0.5
            epsilon_map[j, i] = epsilon_map[i, j]
            sigma_i = param_DD.loc[i1, 'sigma']
            sigma_j = param_DD.loc[j1, 'sigma']
            sigma_map[i, j] = 0.5 * (sigma_i + sigma_j) * (2**(-1 / 6))
            sigma_map[j, i] = sigma_map[i, j]
            cutoff_map[i, j] = 0.5 * (sigma_i + sigma_j)
            cutoff_map[j, i] = cutoff_map[i, j]
    # add protein-DNA interactions
    all_param_PD = mol.protein_dna_particle_definition
    param_dna_PD = all_param_PD[(all_param_PD['molecule'] == 'DNA') & (all_param_PD['DNA'] == mol.dna_type)].copy()
    param_dna_PD.index = param_dna_PD['name']
    param_dna_PD = param_dna_PD.loc[_dna_3spn2_atom_names].copy()
    param_dna_PD.index = list(range(len(param_dna_PD.index)))
    param_protein_PD =  all_param_PD[(all_param_PD['molecule'] == 'Protein')].copy()
    param_protein_PD.index = param_protein_PD['name']
    param_protein_PD = param_protein_PD.loc[['CA']].copy() # protein only has CA type CG atom
    param_protein_PD.index = list(range(len(param_protein_PD.index)))
    param_PD = pd.concat([param_dna_PD, param_protein_PD], ignore_index=True)
    for i1 in range(len(_dna_3spn2_atom_names)):
        i = i1 + len(_amino_acids)
        epsilon_i = param_PD.loc[i1, 'epsilon']
        epsilon_j = param_PD.loc[len(_dna_3spn2_atom_names), 'epsilon']
        epsilon_map[i, :len(_amino_acids)] = (epsilon_i * epsilon_j)**0.5
        epsilon_map[:len(_amino_acids), i] = epsilon_map[i, :len(_amino_acids)]
        sigma_i = param_PD.loc[i1, 'sigma']
        sigma_j = param_PD.loc[len(_dna_3spn2_atom_names), 'sigma']
        sigma_map[i, :len(_amino_acids)] = 0.5 * (sigma_i + sigma_j)
        sigma_map[:len(_amino_acids), i] = sigma_map[i, :len(_amino_acids)]
        cutoff_map[i, :len(_amino_acids)] = cutoff_PD.value_in_unit(unit.nanometer)
        cutoff_map[:len(_amino_acids), i] = cutoff_map[i, :len(_amino_acids)]
    max_cutoff = np.amax(cutoff_map)
    # epsilon_map, sigma_map, and cutoff_map are symmetric
    vdwl.addTabulatedFunction(
        'epsilon_map',
        mm.Discrete2DFunction(
            n_atom_types,
            n_atom_types,
            epsilon_map.flatten(order='F').tolist(),
        ),
    )
    vdwl.addTabulatedFunction(
        'sigma_map',
        mm.Discrete2DFunction(
            n_atom_types,
            n_atom_types,
            sigma_map.flatten(order='F').tolist(),
        ),
    )
    vdwl.addTabulatedFunction(
        'cutoff_map',
        mm.Discrete2DFunction(
            n_atom_types,
            n_atom_types,
            cutoff_map.flatten(order='F').tolist(),
        ),
    )
    vdwl.addPerParticleParameter('atom_type')
    # add atom type
    for _, row in mol.atoms.iterrows():
        resname = row['resname']
        name = row['name']
        if (resname in _amino_acids) and (name == 'CA'):
            vdwl.addParticle([_amino_acids.index(resname)])
        elif (resname in _dna_nucleotides) and (name in _dna_3spn2_atom_names):
            vdwl.addParticle([len(_amino_acids) + _dna_3spn2_atom_names.index(name)])
        else:
            sys.exit(f'Cannot recognize atom with resname {resname} and name {name}.')
    # add exclusions
    for _, row in mol.exclusions.iterrows():
        vdwl.addExclusion(int(row['a1']), int(row['a2']))
    # set PBC, cutoff, and force group
    if mol.use_pbc:
        vdwl.setNonbondedMethod(vdwl.CutoffPeriodic)
    else:
        vdwl.setNonbondedMethod(vdwl.CutoffNonPeriodic)
    vdwl.setCutoffDistance(max_cutoff)
    vdwl.setForceGroup(force_group)
    return vdwl


def all_smog_3spn2_elec_term(mol, salt_conc=150 * unit.millimolar, temperature=300 * unit.kelvin, 
                             elec_DD_charge_scale=0.6, cutoff_DD=5 * unit.nanometer, 
                             cutoff_PP_PD=3.141504539 * unit.nanometer, dielectric_PP_PD=78, force_group=12):
    """
    Combine all the SMOG and 3SPN2 electrostatic interactions into one force. 
    
    CG atom types: 
    Type 0 for zero-charge CG atoms. 
    Type 1 for ARG and LYS CA atoms. 
    Type 2 for ASP and GLU CA atoms. 
    Type 3 for phosphate CG atoms. 

    """
    C = salt_conc.value_in_unit(unit.molar)
    T = temperature.value_in_unit(unit.kelvin)
    print(f'For electrostatic interactions, set monovalent salt concentration as {1000 * C} mM.')
    print(f'For electrostatic interactions, set temperature as {T} K.')
    e = 249.4 - 0.788 * T + 7.2E-4 * T**2
    a = 1 - 0.2551 * C + 5.151E-2 * C**2 - 6.889E-3 * C**3
    dielectric_DD = e * a
    print(f'DNA-DNA dielectric constant is {dielectric_DD}')
    print(f'Protein-protein and protein-DNA dielectric constant is {dielectric_PP_PD}.')
    elec = mm.CustomNonbondedForce('''energy;
           energy=alpha*exp(-r/ldby)*step(cutoff-r)/r;
           alpha=alpha_map(cg_atom_type1, cg_atom_type2);
           ldby=ldby_map(cg_atom_type1, cg_atom_type2);
           cutoff=cutoff_map(cg_atom_type1, cg_atom_type2)''')
    n_atom_types = 4
    charge_list = [0, 1, -1, -1]
    # use Discrete2DFunction to define mappings for alpha, sigma, and cutoff
    alpha_map = np.zeros((n_atom_types, n_atom_types))
    ldby_map = np.zeros((n_atom_types, n_atom_types))
    cutoff_map = np.zeros((n_atom_types, n_atom_types))
    # set mappings
    for i in range(n_atom_types):
        for j in range(i, n_atom_types):
            q_i = charge_list[i]
            q_j = charge_list[j]
            if (i == 3) and (j == 3):
                # phosphate-phosphate electrostatic interactions
                q_i *= elec_DD_charge_scale
                q_j *= elec_DD_charge_scale
                cutoff_ij = cutoff_DD
                denominator = 4 * np.pi * VEP * dielectric_DD / (NA * (EC**2))
                denominator = denominator.value_in_unit(unit.kilojoule_per_mole**-1 * unit.nanometer**-1)
                ldby_ij = (dielectric_DD * VEP * kB * temperature / (2.0 * NA * (EC**2) * salt_conc))**0.5
            else:
                cutoff_ij = cutoff_PP_PD
                denominator = 4 * np.pi * VEP * dielectric_PP_PD / (NA * (EC**2))
                denominator = denominator.value_in_unit(unit.kilojoule_per_mole**-1 * unit.nanometer**-1)
                ldby_ij = (dielectric_PP_PD * VEP * kB * temperature / (2.0 * NA * (EC**2) * salt_conc))**0.5
            alpha_map[i, j] = q_i * q_j / denominator
            alpha_map[j, i] = alpha_map[i, j]
            cutoff_map[i, j] = cutoff_ij.value_in_unit(unit.nanometer)
            cutoff_map[j, i] = cutoff_map[i, j]
            ldby_map[i, j] = ldby_ij.value_in_unit(unit.nanometer)
            ldby_map[j, i] = ldby_map[i, j]
    max_cutoff = np.amax(cutoff_map)
    # alpha_map, ldby_map, and cutoff_map are symmetric
    elec.addTabulatedFunction(
        'alpha_map',
        mm.Discrete2DFunction(
            n_atom_types,
            n_atom_types,
            alpha_map.flatten(order='F').tolist(),
        ),
    )
    elec.addTabulatedFunction(
        'ldby_map',
        mm.Discrete2DFunction(
            n_atom_types,
            n_atom_types,
            ldby_map.flatten(order='F').tolist(),
        ),
    )
    elec.addTabulatedFunction(
        'cutoff_map',
        mm.Discrete2DFunction(
            n_atom_types,
            n_atom_types,
            cutoff_map.flatten(order='F').tolist(),
        ),
    )
    elec.addPerParticleParameter('cg_atom_type')
    # add atom type
    for _, row in mol.atoms.iterrows():
        resname = row['resname']
        name = row['name']
        if (resname in ['ARG', 'LYS']) and (name == 'CA'):
            elec.addParticle([1])
        elif (resname in ['ASP', 'GLU']) and (name == 'CA'):
            elec.addParticle([2])
        elif (resname in _dna_nucleotides) and (name == 'P'):
            elec.addParticle([3])
        else:
            elec.addParticle([0])
    # add exclusions
    for _, row in mol.exclusions.iterrows():
        elec.addExclusion(int(row['a1']), int(row['a2']))
    # set PBC, cutoff, and force group
    if mol.use_pbc:
        elec.setNonbondedMethod(elec.CutoffPeriodic)
    else:
        elec.setNonbondedMethod(elec.CutoffNonPeriodic)
    elec.setCutoffDistance(max_cutoff)
    elec.setForceGroup(force_group)
    return elec


def dh_elec_term_map(mol, salt_conc=150.0 * unit.millimolar, temperature=300.0 * unit.kelvin,
                     cutoff=4.0 * unit.nanometer, distance_dependent_dielectric=True,
                     manning_scalar=1.0, force_group=6):
    '''
    Debye-Huckel potential.
    CG atom types:
    Type 0 for protein CG atoms.
    Type 1 for DNA CG atoms.
    '''
    NA = unit.AVOGADRO_CONSTANT_NA # Avogadro constant
    kB = unit.BOLTZMANN_CONSTANT_kB  # Boltzmann constant
    EC = 1.602176634e-19 * unit.coulomb # elementary charge
    VEP = 8.8541878128e-12 * unit.farad / unit.meter # vacuum electric permittivity
    alpha = NA * EC ** 2 / (4 * np.pi * VEP)
    gamma = VEP * kB * temperature / (2.0 * NA * salt_conc * EC ** 2)
    # use a distance-dependent relative permittivity (dielectric)
    dielectric_water = 78.4
    A = -8.5525
    kappa = 7.7839
    B = dielectric_water - A
    zeta = 0.03627
    alpha_value = alpha.value_in_unit(unit.kilojoule_per_mole * unit.nanometer)
    gamma_value = gamma.value_in_unit(unit.nanometer ** 2)

    # For mapping switching functions differently for p-p, p-n, and n-n interactions;
    # p-p switch, p-n no switch, n-n no switch
    # amino acids: atomtype = 0, nucleotides: atomtype = 1;
    n_atom_types = 2

    # Manning function for each atom type;
    # p-p = p-n = 1.0, n-n = 0.36;
    # Mimicking Manning codensation in the dna-dna interaction
    manning_coeff_map = np.zeros((n_atom_types, n_atom_types))
    for idx in range(0, 2, 1):
        for jdx in range(0, 2, 1):
            if (idx == 0 and jdx == 0):
                manning_coeff_map[idx, jdx] = 1.0
            elif (idx == 1 and jdx == 1):
                manning_coeff_map[idx, jdx] = manning_scalar
            else:
                manning_coeff_map[idx, jdx] = 1.0
    manning_coeff_map = manning_coeff_map.ravel().tolist()

    # Spell out the switch function;
    energy = (f'''energy;
                  energy=manning_coeff*q1*q2*{alpha_value}*exp(-r/ldby)/(dielectric*r);
                  manning_coeff=manning_coeff_map(atom_type1, atom_type2);
                  ldby=(dielectric*{gamma_value})^0.5;
              ''')
    if distance_dependent_dielectric:
        energy += f'''dielectric={A}+{B}/(1+{kappa}*exp(-{zeta}*{B}*r));'''
    else:
        energy += f'''dielectric={dielectric_water};'''

    elec = mm.CustomNonbondedForce(energy)
    elec.addTabulatedFunction(
        'manning_coeff_map',
        mm.Discrete2DFunction(
            n_atom_types,
            n_atom_types,
            manning_coeff_map,
        ),
    )
    elec.addPerParticleParameter('atom_type')
    elec.addPerParticleParameter('q')

    # add atom type
    for _, row in mol.atoms.iterrows():
        if row['resname'] in _amino_acids:
            elec.addParticle([0, row['charge']])
        else:
            assert row['charge'] == -1, 'Manning condensation only makes sense with -1 charges on DNA beads.'
            elec.addParticle([1, row['charge']])

    for _, row in mol.exclusions.iterrows():
        elec.addExclusion(int(row['a1']), int(row['a2']))
    if mol.use_pbc:
        elec.setNonbondedMethod(elec.CutoffPeriodic)
    else:
        elec.setNonbondedMethod(elec.CutoffNonPeriodic)
    elec.setCutoffDistance(cutoff)
    elec.setForceGroup(force_group)
    return elec


# The diagnostic evaluator selects individual terms from this same expression.
_ION_SR_SUM = 'hydr1+hydr2+vdwl+elec_corr'


def _positive_length_nm(value, name):
    if not unit.is_quantity(value) or not value.unit.is_compatible(unit.nanometer):
        raise TypeError(f'{name} must be a length quantity, e.g. 1.2 * unit.nanometer')
    length = value.value_in_unit(unit.nanometer)
    if isinstance(length, bool) or not isinstance(length, Real):
        raise TypeError(f'{name} must be a scalar length')
    if not math.isfinite(length) or length <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(length)


def all_smog_MJ_3spn2_explicit_ion_vdwl_hydr_elec_term(
        mol, force_group_sr=12, force_group_PME=13, dielectric_cutoff=None,
        pme_ewald_tolerance=None, pme_cutoff=None):
    """
    Define SMOG-MJ, 3SPN2 and explicit ion nonbonded interactions.

    dielectric_cutoff sets the short-range correction distance only.
    None retains pair-specific r_D + 10*zeta and OpenMM's PME defaults.
    """
    if pme_ewald_tolerance is not None:
        if isinstance(pme_ewald_tolerance, bool) or not isinstance(pme_ewald_tolerance, Real):
            raise TypeError('pme_ewald_tolerance must be a real number')
        if not 0 < pme_ewald_tolerance < 0.5:
            raise ValueError('pme_ewald_tolerance must be between 0 and 0.5 (exclusive)')
    if pme_cutoff is not None:
        pme_nm = _positive_length_nm(pme_cutoff, 'pme_cutoff')
        if getattr(mol, 'system', None) is not None:
            box = mol.system.getDefaultPeriodicBoxVectors()
            if 2 * pme_nm > min(v[i].value_in_unit(unit.nanometer) for i, v in enumerate(box)):
                raise ValueError('pme_cutoff exceeds half the shortest default box dimension')
    if dielectric_cutoff is None:
        correction_gate = 'step(cutoff_elec_corr-r)'
    else:
        cutoff_nm = _positive_length_nm(dielectric_cutoff, 'dielectric_cutoff')
        # LAMMPS coul/diel uses r < cutoff. OpenMM step(0) is 1.
        correction_gate = '(1-step(r-cutoff_elec_corr))'

    # set vdwl, hydration, and short range elec correction for normal pairs with CustomNonbondedForce
    hydr_vdwl_elec_corr = mm.CustomNonbondedForce(f'''energy;
                          energy={_ION_SR_SUM};
                          hydr1=gamma1*(exp(-(r-mu1)^2/(2*eta1^2))-offset_hydr1)*step(cutoff_hydr1-r);
                          offset_hydr1=exp(-(cutoff_hydr1-mu1)^2/(2*eta1^2));
                          hydr2=gamma2*(exp(-(r-mu2)^2/(2*eta2^2))-offset_hydr2)*step(cutoff_hydr2-r);
                          offset_hydr2=exp(-(cutoff_hydr2-mu2)^2/(2*eta2^2));
                          gamma1=gamma1_map(atom_type1, atom_type2);
                          gamma2=gamma2_map(atom_type1, atom_type2);
                          mu1=mu1_map(atom_type1, atom_type2);
                          mu2=mu2_map(atom_type1, atom_type2);
                          eta1=eta1_map(atom_type1, atom_type2);
                          eta2=eta2_map(atom_type1, atom_type2);
                          cutoff_hydr1=cutoff_hydr1_map(atom_type1, atom_type2);
                          cutoff_hydr2=cutoff_hydr2_map(atom_type1, atom_type2);
                          vdwl=4*epsilon*((sigma/r)^12-(sigma/r)^6-offset_vdwl)*step(cutoff_vdwl-r);
                          offset_vdwl=(sigma/cutoff_vdwl)^12-(sigma/cutoff_vdwl)^6;
                          epsilon=epsilon_map(atom_type1, atom_type2);
                          sigma=sigma_map(atom_type1, atom_type2);
                          cutoff_vdwl=cutoff_vdwl_map(atom_type1, atom_type2);
                          elec_corr=alpha*{correction_gate}*(1/dielectric-1/78.0)/r;
                          dielectric=(41.6+36.4*tanh((r-r_D)/zeta))*switch_elec_corr+78.0*(1-switch_elec_corr);
                          alpha=alpha_map(atom_type1, atom_type2);
                          r_D=r_D_map(atom_type1, atom_type2);
                          zeta=zeta_map(atom_type1, atom_type2);
                          switch_elec_corr=switch_elec_corr_map(atom_type1, atom_type2);
                          cutoff_elec_corr=cutoff_elec_corr_map(atom_type1, atom_type2);
                          ''')
    df_param_hydr_vdwl_elec_corr = pd.read_csv(f'{__location__}/../parameters/smog_3spn2_explicit_ion_parameters.csv',
                                               keep_default_na=False) # unapplicable items are kept as 'N/A'
    _ions = ['NA', 'MG', 'CL']
    all_atom_types = _amino_acids + _dna_3spn2_atom_names + _ions
    n_atom_types = len(all_atom_types)
    atom_type_index_dict = dict(zip(all_atom_types, list(range(n_atom_types))))

    # initialize parameter maps
    epsilon_map = np.zeros((n_atom_types, n_atom_types))
    sigma_map = np.zeros((n_atom_types, n_atom_types))
    cutoff_vdwl_map = np.zeros((n_atom_types, n_atom_types))
    gamma1_map = np.zeros((n_atom_types, n_atom_types))
    gamma2_map = np.zeros((n_atom_types, n_atom_types))
    mu1_map = np.zeros((n_atom_types, n_atom_types))
    mu2_map = np.zeros((n_atom_types, n_atom_types))
    eta1_map = 0.01 * np.ones((n_atom_types, n_atom_types)) # initialize as 0.01 to avoid division by zero
    eta2_map = 0.01 * np.ones((n_atom_types, n_atom_types)) # initialize as 0.01 to avoid division by zero
    cutoff_hydr1_map = 1.2 * np.ones((n_atom_types, n_atom_types)) # 1.2 nm is the hydration cutoff
    cutoff_hydr2_map = 1.2 * np.ones((n_atom_types, n_atom_types)) # 1.2 nm is the hydration cutoff
    alpha_map = np.zeros((n_atom_types, n_atom_types))
    r_D_map = np.zeros((n_atom_types, n_atom_types))
    zeta_map = 0.01 * np.ones((n_atom_types, n_atom_types)) # initialize as 0.01 to avoid division by zero
    switch_elec_corr_map = np.zeros((n_atom_types, n_atom_types))
    cutoff_elec_corr_map = np.zeros((n_atom_types, n_atom_types))

    # set parameters for protein-protein pairs
    # protein-protein vdwl interactions are all MJ potentials
    param_PP_MJ = pd.read_csv(os.path.abspath(f'{__location__}/../parameters/pp_MJ.csv'))
    for _, row in param_PP_MJ.iterrows():
        atom_type1, atom_type2 = row['atom_type1'], row['atom_type2']
        i = atom_type_index_dict[atom_type1]
        j = atom_type_index_dict[atom_type2]
        epsilon_map[i, j] = row['epsilon (kj/mol)']
        epsilon_map[j, i] = epsilon_map[i, j]
        sigma_map[i, j] = row['sigma (nm)']
        sigma_map[j, i] = sigma_map[i, j]
        cutoff_vdwl_map[i, j] = row['cutoff_LJ (nm)']
        cutoff_vdwl_map[j, i] = cutoff_vdwl_map[i, j]

    # set parameters for DNA-DNA pairs except phosphate-phosphate pairs
    # be careful with the definition of sigma_map and cutoff_vdwl_map
    # in the original 3SPN2, potential is defined as epsilon*((sigma/r)^12-2*(sigma/r)^6) with cutoff as sigma
    # note for epsilon*((sigma/r)^12-2*(sigma/r)^6), the minimum is at r = sigma
    # here we use 4*epsilon*((sigma'/r)^12-(sigma'/r)^6) instead, with sigma' = 2^(-1/6)*sigma
    # note epsilon*((sigma/r)^12-2*(sigma/r)^6) = 4*epsilon*((sigma'/r)^12-(sigma'/r)^6)
    param_DD = mol.particle_definition[mol.particle_definition['DNA'] == mol.dna_type].copy()
    param_DD.index = param_DD['name'] # rearrange to make sure the row order is based on dna_atom_names
    param_DD = param_DD.loc[_dna_3spn2_atom_names]
    param_DD.index = list(range(len(param_DD.index)))
    for i1 in range(len(_dna_3spn2_atom_names)):
        for j1 in range(i1, len(_dna_3spn2_atom_names)):
            a_i = _dna_3spn2_atom_names[i1]
            a_j = _dna_3spn2_atom_names[j1]
            if (a_i == 'P') and (a_j == 'P'):
                # do not set phosphate-phosphate vdwl parameters here
                # phosphate-phosphate vdwl parameters are set elsewhere
                continue
            i = atom_type_index_dict[a_i]
            j = atom_type_index_dict[a_j]
            epsilon_i = param_DD.loc[i1, 'epsilon']
            epsilon_j = param_DD.loc[j1, 'epsilon']
            epsilon_map[i, j] = (epsilon_i * epsilon_j)**0.5
            epsilon_map[j, i] = epsilon_map[i, j]
            sigma_i = param_DD.loc[i1, 'sigma']
            sigma_j = param_DD.loc[j1, 'sigma']
            # sigma_i and sigma_j are the original sigma values, while sigam_map saves sigma'=2^(-1/6)*sigma.
            sigma_map[i, j] = 0.5 * (sigma_i + sigma_j) * (2**(-1/6)) # be careful with the definition of sigma_map
            sigma_map[j, i] = sigma_map[i, j]
            cutoff_vdwl_map[i, j] = 0.5 * (sigma_i + sigma_j) # be careful with the definition of cutoff_vdwl_map
            cutoff_vdwl_map[j, i] = cutoff_vdwl_map[i, j]

    # set parameters for protein-DNA pairs
    # we directly assign protein-DNA interaction parameters, which is convenient
    # note cutoff is different from the value in implicit solvent SMOG+3SPN2 model
    amino_acid_atom_type_indices = np.array([atom_type_index_dict[i] for i in _amino_acids])
    dna_atom_type_indices = np.array([atom_type_index_dict[i] for i in _dna_3spn2_atom_names])
    v1, v2 = np.meshgrid(amino_acid_atom_type_indices, dna_atom_type_indices, indexing='ij')
    v1 = v1.flatten()
    v2 = v2.flatten()
    epsilon_map[v1, v2] = 0.02987572 * _kcal_to_kj
    epsilon_map[v2, v1] = 0.02987572 * _kcal_to_kj
    sigma_map[v1, v2] = 0.57
    sigma_map[v2, v1] = 0.57
    cutoff_vdwl_map[v1, v2] = 2**(1/6) * 0.57
    cutoff_vdwl_map[v2, v1] = 2**(1/6) * 0.57

    # set vdwl and hydration parameters for pairs where at least one atom is ion or phosphate
    _positive_amino_acids = ['ARG', 'LYS'] # HIS is recognized as neutral amino acid
    _negative_amino_acids = ['ASP', 'GLU']
    _charged_amino_acids = _positive_amino_acids + _negative_amino_acids
    _neutral_amino_acids = [i for i in _amino_acids if i not in _charged_amino_acids]
    _charge_dict = {'AA+': 1.0, 'AA-': -1.0, 'P': -1.0, 'NA': 1.0, 'MG': 2.0, 'CL': -1.0}
    for _, row in df_param_hydr_vdwl_elec_corr.iterrows():
        atom_type1 = row['atom_type1']
        atom_type2 = row['atom_type2']
        assert (atom_type1 in _ions) or (atom_type1 == 'P') # atom_type1 is ion or phosphate
        i = atom_type_index_dict[atom_type1] # i is always a integer
        if atom_type2 in atom_type_index_dict:
            j = atom_type_index_dict[atom_type2]
        elif atom_type2 == 'AA':
            j = [atom_type_index_dict[k] for k in _neutral_amino_acids]
        elif atom_type2 == 'AA+':
            j = [atom_type_index_dict[k] for k in _positive_amino_acids]
        elif atom_type2 == 'AA-':
            j = [atom_type_index_dict[k] for k in _negative_amino_acids]
        else:
            sys.exit(f'Cannot recognize atom type {atom_type2}.')
        epsilon_map[i, j] = row['epsilon']
        epsilon_map[j, i] = epsilon_map[i, j]
        sigma_map[i, j] = row['sigma']
        sigma_map[j, i] = sigma_map[i, j]
        cutoff_vdwl_map[i, j] = row['cutoff_lj']
        cutoff_vdwl_map[j, i] = cutoff_vdwl_map[i, j]
        if row['gamma1'] != 'N/A':
            gamma1_map[i, j] = row['gamma1']
            gamma1_map[j, i] = gamma1_map[i, j]
            mu1_map[i, j] = row['mu1']
            mu1_map[j, i] = mu1_map[i, j]
            eta1_map[i, j] = row['eta1']
            eta1_map[j, i] = eta1_map[i, j]
        if row['gamma2'] != 'N/A':
            gamma2_map[i, j] = row['gamma2']
            gamma2_map[j, i] = gamma2_map[i, j]
            mu2_map[i, j] = row['mu2']
            mu2_map[j, i] = mu2_map[i, j]
            eta2_map[i, j] = row['eta2']
            eta2_map[j, i] = eta2_map[i, j]
        if row['r_D'] != 'N/A':
            q1 = _charge_dict[atom_type1]
            q2 = _charge_dict[atom_type2]
            alpha_map[i, j] = (q1 * q2 * NA * (EC**2) / (4 * np.pi * VEP)).value_in_unit(unit.kilojoule_per_mole * unit.nanometer)
            alpha_map[j, i] = alpha_map[i, j]
            r_D_map[i, j] = row['r_D']
            r_D_map[j, i] = r_D_map[i, j]
            zeta_map[i, j] = row['zeta']
            zeta_map[j, i] = zeta_map[i, j]
            switch_elec_corr_map[i, j] = 1.0
            switch_elec_corr_map[j, i] = switch_elec_corr_map[i, j]
            cutoff_elec_corr_map[i, j] = (r_D_map[i, j] + 10 * zeta_map[i, j]
                                          if dielectric_cutoff is None else cutoff_nm)
            cutoff_elec_corr_map[j, i] = cutoff_elec_corr_map[i, j]

    # get global cutoff
    global_cutoff = max(np.max(cutoff_vdwl_map), np.max(cutoff_hydr1_map),
                        np.max(cutoff_hydr2_map), np.max(cutoff_elec_corr_map))

    # check parameters and add parameters to the custom nonbonded force
    assert np.min(epsilon_map) > 0 # ensure no missing epsilon parameters
    assert np.min(sigma_map) > 0 # ensure no missing sigma parameters
    assert np.min(cutoff_vdwl_map) > 0 # ensure no missing vdwl cutoff parameters
    gamma1_map = gamma1_map.flatten(order='F').tolist()
    gamma2_map = gamma2_map.flatten(order='F').tolist()
    mu1_map = mu1_map.flatten(order='F').tolist()
    mu2_map = mu2_map.flatten(order='F').tolist()
    eta1_map = eta1_map.flatten(order='F').tolist()
    eta2_map = eta2_map.flatten(order='F').tolist()
    cutoff_hydr1_map = cutoff_hydr1_map.flatten(order='F').tolist()
    cutoff_hydr2_map = cutoff_hydr2_map.flatten(order='F').tolist()
    epsilon_map = epsilon_map.flatten(order='F').tolist()
    sigma_map = sigma_map.flatten(order='F').tolist()
    cutoff_vdwl_map = cutoff_vdwl_map.flatten(order='F').tolist()
    alpha_map = alpha_map.flatten(order='F').tolist()
    r_D_map = r_D_map.flatten(order='F').tolist()
    zeta_map = zeta_map.flatten(order='F').tolist()
    switch_elec_corr_map = switch_elec_corr_map.flatten(order='F').tolist()
    cutoff_elec_corr_map = cutoff_elec_corr_map.flatten(order='F').tolist()

    hydr_vdwl_elec_corr.addTabulatedFunction('gamma1_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, gamma1_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('gamma2_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, gamma2_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('mu1_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, mu1_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('mu2_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, mu2_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('eta1_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, eta1_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('eta2_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, eta2_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('cutoff_hydr1_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, cutoff_hydr1_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('cutoff_hydr2_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, cutoff_hydr2_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('epsilon_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, epsilon_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('sigma_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, sigma_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('cutoff_vdwl_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, cutoff_vdwl_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('alpha_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, alpha_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('r_D_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, r_D_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('zeta_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, zeta_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('switch_elec_corr_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, switch_elec_corr_map))
    hydr_vdwl_elec_corr.addTabulatedFunction('cutoff_elec_corr_map',
                        mm.Discrete2DFunction(n_atom_types, n_atom_types, cutoff_elec_corr_map))

    # set atom types
    hydr_vdwl_elec_corr.addPerParticleParameter('atom_type')
    for _, row in mol.atoms.iterrows():
        resname = row['resname']
        name = row['name']
        if (resname in _amino_acids) and (name == 'CA'):
            hydr_vdwl_elec_corr.addParticle([atom_type_index_dict[resname]])
        elif (resname in _dna_nucleotides) and (name in _dna_3spn2_atom_names):
            hydr_vdwl_elec_corr.addParticle([atom_type_index_dict[name]])
        elif (resname in _ions) and (name in _ions):
            hydr_vdwl_elec_corr.addParticle([atom_type_index_dict[resname]])
        else:
            sys.exit(f'Cannot recognize atom with resname {resname} and name {name}.')

    # set exclusions, nonbonded method, and force group
    assert hasattr(mol, 'exclusions'), 'Please set exclusions'
    for _, row in mol.exclusions.iterrows():
        hydr_vdwl_elec_corr.addExclusion(int(row['a1']), int(row['a2']))
    if mol.use_pbc:
        hydr_vdwl_elec_corr.setNonbondedMethod(hydr_vdwl_elec_corr.CutoffPeriodic)
    else:
        hydr_vdwl_elec_corr.setNonbondedMethod(hydr_vdwl_elec_corr.CutoffNonPeriodic)
    hydr_vdwl_elec_corr.setCutoffDistance(global_cutoff)
    hydr_vdwl_elec_corr.setForceGroup(force_group_sr)

    # set elec PME
    elec_PME = mm.NonbondedForce()
    # OpenMM has no global dielectric for PME; scaling each charge by
    # 1/sqrt(78) makes every Coulomb pair product q_i*q_j/78.
    pme_charge_scale = 1 / np.sqrt(78.0)
    # set per particle parameters
    for i, row in mol.atoms.iterrows():
        name = row['name']
        resname = row['resname']
        if (name == 'CA') and (resname in _amino_acids):
            if resname in _positive_amino_acids:
                elec_PME.addParticle(1 * pme_charge_scale, 0, 0)
            elif resname in _negative_amino_acids:
                elec_PME.addParticle(-1 * pme_charge_scale, 0, 0)
            else:
                elec_PME.addParticle(0, 0, 0)
        elif (resname in _dna_nucleotides) and (name in _dna_3spn2_atom_names):
            if name == 'P':
                elec_PME.addParticle(-1 * pme_charge_scale, 0, 0)
            else:
                elec_PME.addParticle(0, 0, 0)
        elif (resname in _ions) and (name in _ions):
            elec_PME.addParticle(_charge_dict[name] * pme_charge_scale, 0, 0)
        else:
            sys.exit(f'Cannot recognize atom with resname {resname} and name {name}.')

    # add exceptions
    for _, row in mol.exclusions.iterrows():
        elec_PME.addException(int(row['a1']), int(row['a2']), 0, 0, 0)

    # set nonbonded method and force group
    elec_PME.setNonbondedMethod(elec_PME.PME)
    if pme_ewald_tolerance is not None:
        elec_PME.setEwaldErrorTolerance(float(pme_ewald_tolerance))
    if pme_cutoff is not None:
        elec_PME.setCutoffDistance(pme_nm * unit.nanometer)
    elec_PME.setForceGroup(force_group_PME)

    return hydr_vdwl_elec_corr, elec_PME
