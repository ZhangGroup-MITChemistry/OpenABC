# Tutorials

These tutorials cover simulation setup and analysis with OpenABC models.

- [SMOG + 3SPN2 with explicit ions](SMOG-3SPN2-explicit-ion/README.md) shows how to prepare 1APL, add salt, run short CPU dynamics and replay the saved energies.

- MOFF-protein-condensate explains 
    1. setting simulations of a protein with both folded and disordered domains using MOFF; 
    2. setting up condensate simulations with MOFF; 
    3. converting coarse-grained configurations with only alpha carbons to atomistic structures (with REMO or pdbfixer);
    4. analyzing slab simulation trajectories to compute density profiles. 

- HPS-protein-condensate explains
    1. setting up simulations of a single protein with HPS;
    2. setting up condensate simulations with HPS. 

- MOFF-protein-MRG-dsDNA-condensate explains setting up complex condensate simulations with MOFF and MRG-DNA.

- MRG-dsDNA provides an example for running simulations of a dsDNA with MRG. 

- Mpipi-protein-RNA-condensate shows how to run protein-RNA condensate simulation. 

- SMOG-3SPN2-two-nucleosomes shows how to run the simulation of two nucleosomes with SMOG and 3SPN2 models. 

- NEAT-DNA-dsDNA provides an example for running simulations of a dsDNA with NEAT-DNA. 

- NEAT-DNA-MOFF-protein-nucleosome provides an example for running simulations of a nucleosome with NEAT-DNA and MOFF. 

- build-new-forcefield provides the tutorial for building a new force field. 

To view the structures and trajectories, we use nglview package in some tutorials to render the structures or trajectories directly in the jupyter notebook. Based on our test, nglview is not very robust and sometimes it fails to render. Increase notebook output limit (with command `jupyter notebook --NotebookApp.iopub_data_rate_limit=10000000`), rerun the code block, or restart the kernel may be helpful. Users can also use other popular tools to view the structures, such as VMD and Mol* Viewer. 

