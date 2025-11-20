
Recommended Datasets Setup:
---------------------------

The paths to datasets used for training and validation (both requierd for training) can be specified in the master_config.yaml.
For accountability, traceability and reproduceability, we recommend making a DATASETS/ directory and saving the explicit .xyz files used in training as well as later in evaluation, there.

This directory should contain your training and validation datasets in extended XYZ format.

Required files for training (according to default path settings):
---------------
- train_ds.xyz       : Training dataset
- validation_ds.xyz  : Validation dataset


Extended XYZ Format Example:
----------------------------

Each structure in the .xyz file follows this format:

<number_of_atoms>
Lattice="a 0 0 0 b 0 0 0 c" Properties=species:S:1:pos:R:3 REF_energy=<energy> REF_forces="fx1 fy1 fz1 fx2 fy2 fz2 ..." pbc="T T T"
<atom1_symbol> <x1> <y1> <z1>
<atom2_symbol> <x2> <y2> <z2>
...

Example for a water molecule:
------------------------------

3
Lattice="20.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0" Properties=species:S:1:pos:R:3 REF_energy=-76.432 REF_forces="0.001 -0.002 0.003 0.004 0.005 -0.006 -0.005 -0.003 0.003" pbc="F F F"
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692


Key Components:
---------------

1. Line 1: Number of atoms in the structure

2. Line 2 (header): Contains metadata
   - Lattice: Simulation box dimensions (3x3 matrix as 9 numbers)
   - Properties: Column format specification
     * species:S:1 = atomic symbols (1 string per atom)
     * pos:R:3 = positions (3 real numbers per atom)
   - REF_energy: Total energy of the structure (single value)
   - REF_forces: Force vector for each atom (3 values per atom, space-separated)
   - pbc: Periodic boundary conditions (T=True, F=False for x,y,z)

3. Lines 3+: Atomic coordinates
   - Format: <element_symbol> <x> <y> <z>
   - One line per atom


Important Notes:
----------------

1. Energy and force keys (REF_energy, REF_forces) must match what's specified in master_config.yaml:
   - model.energy_key (default: "REF_energy")
   - model.forces_key (default: "REF_forces")

2. Force values must be in the same order as atoms (fx1 fy1 fz1 fx2 fy2 fz2 ...)

3. Units typically:
   - Positions: Angstroms
   - Energy: eV (or your preferred energy unit)
   - Forces: eV/Angstrom (or consistent with energy unit)

4. For training: multiple structures are concatenated in the same file:
   
   3
   Lattice=... REF_energy=... REF_forces="..."
   O 0.0 0.0 0.0
   H 1.0 0.0 0.0
   H 0.0 1.0 0.0
   3
   Lattice=... REF_energy=... REF_forces="..."
   O 0.1 0.1 0.1
   H 1.1 0.1 0.1
   H 0.1 1.1 0.1
   ...

5. Many quantum chemistry packages have converters to extended XYZ format, or you can use ASE (Atomic Simulation Environment) to convert:

   ```python
   from ase.io import read, write

   # Read from other format
  atoms = read('input.file')

  # Add energy and forces as info
  atoms.info['REF_energy'] = energy_value
  atoms.arrays['REF_forces'] = forces_array

  # Write to extended XYZ
  write('output.xyz', atoms)
  ```

6. General information about the .xyz and extended format using ase at: https://ase-lib.org/ase/io/formatoptions.html#extxyz
