# Minimal MACE Training Pipeline to be abstracted for specific experiments 

This is a minimal, production-ready pipeline for training MACE (Multi Atomic Cluster Expansion) machine learning models for evaluation of energys and forces of atomistic systems. The pipeline available here is the general framework used for all experiments in the thesis "Machine Learned Interatomic Potentials from Density Functional Theory for Simulation of Nucleobases on Graphene" authored by Arno Schnizler under Maria Fyta at the Department of Computational Biotechnology, RWTH Aachen University. 

Generally the framework of this pipeline was looped over only substituting variables thus producing a variety of MACE models in different experiments. I.e., concretly in this work, a Hyperparameter Scan and a Dataset engineering experiment were run, where in the first experiment different permutations of architectural hyperparameters were investigated and in the latter the training set was selectively sampled in regard to investigating collective variable importance. 


## Overview

The pipeline framework presented here allows for 
- Configuring MACE model training parameters
- Training models locally (CPU) or on HPC clusters via SLURM (GPU)
- Managing training artifacts and outputs


## Directory Structure

```
MACE_PIPELINE_MINIMAL/
├── README.md                      # This file
├── master_config.yaml             # Main configuration file (you only need edit this explicitly (i.e., with a master batch script))
├── read_master_write_config.py    # Configuration manager script
├── run_train.py                   # Training execution script
├── CONFIGS/                       # Generated config files (auto-created)
│   ├── model_config.yaml          # MACE model configuration
│   └── slurm_config               # SLURM job configuration
├── DATASETS/                      # Your training data (you provide this, paths can be again specified in the main config file)
│   ├── train_ds.xyz               # Training dataset
│   └── validation_ds.xyz          # Validation dataset
├── ckpt_dir/                      # Training checkpoints (auto-created)
├── log_dir/                       # Training logs (auto-created)
├── model_dir/                     # Trained models (auto-created)
└── results_dir/                   # Training results/plots (auto-created)
```


## Pipeline Workflow

1. **Configuration Phase** (`read_master_write_config.py`)
   - Reads `master_config.yaml` (this is what you edit!) 
   - Writes config files for SLURM and the MACE model to `CONFIGS/`
   - Cleans up previous run artifacts

2. **Training Phase** (`run_train.py`)
   - Loads configuration files
   - Validates dataset files exist
   - Creates output directories
   - Executes training


## Requirements

### Software Dependencies
- Python 3.8+
- PyYAML (`pip install pyyaml`)
- MACE package installed and available in Python environment
  - Install: `pip install mace-torch` or from source
- For HPC training: Access to an HPC cluster with SLURM scheduler

### Data Requirements (more on this below) 
- Training dataset in extended XYZ format (`.xyz`)
- Validation dataset in extended XYZ format (`.xyz`)
- Datasets must contain:
  - Atomic coordinates
  - Energy values (with key specified in config, default: `REF_energy`)
  - Force vectors (with key specified in config, default: `REF_forces`)


## Quick Start

### 1. Prepare Your Data
Create a `DATASETS/` directory and place your training data 
(or change paths in the master_config.yaml, but we recommend copying specific datasets so that they are conserved):
	
```bash
mkdir DATASETS
# Copy your datasets
cp /path/to/your/train_dataset.xyz DATASETS/train_ds.xyz
cp /path/to/your/validation_dataset.xyz DATASETS/validation_ds.xyz
```

### 2. Configure Training
Manually or with a master pipeline script edit the `master_config.yaml` to set specific training parameters 
(rigorous information about these is to be obtained from the original methods papers, general intuition is given here also (below)).

### 3. Generate Configuration Files
Run the configuration manager to parse your master config and set up the environment:

```bash
python read_master_write_config.py
```

This will:
- Clean previous training artifacts (i.e., from testing the setup or after adjusting a hyperparameter) (checkpoints, logs, models, results)
- Generate `CONFIGS/model_config.yaml` for MACE
- Generate `CONFIGS/slurm_config` for SLURM submission

### 4. Run training either locally on CPU (used by us only for testing the setup) or via HPC GPUs (used by us for actual production, this pipeline is configured for slurm managed systems):

```bash
python run_train.py --config CONFIGS/model_config.yaml --device local
```
or 
```bash
python run_train.py --config CONFIGS/model_config.yaml --device slurm
```

This will:
- Start training either locally or on SLURM HPC GPUs
- Produces outputs:
  **Checkpoints** -> `ckpt_dir/`: Model snapshots during training
  **Logs** -> `log_dir/`: Training logs and metrics
  **Models** -> `model_dir/`: Final trained models
  **Results** -> `results_dir/`: Basic loss curves and analysis plots


### Configuration Guide (for more general insight see original methods paper & MACE sourcecode)
## Core MACE Architecture Hyperparameters

- **`max_L`**: Maximum symmetry order of passed messages
  - `0`: Scalar features only
  - `1`: Vector Features
  - `2<=`: Higher order tensorial features
- **`num_channels`** 
- **`num_interactions`**: Number of message passing layers
- **`r_max`**: Edge construction cutoff radius in (float and in Angstroms)

### Training Parameters

- **`batch_size`**: Number of structures per batch
- **`max_num_epochs`**: Maximum training iterations
- **`patience`**: How many epochs wo. improving will constitute an early stopping
- **`lr`**: Initial learning rate, scaled by scheduler
- **`scheduler_patience`**: Epochs before reducing learning rate

### Loss Function Weights

- **`energy_weight`**: Weight for energy prediction loss
- **`forces_weight`**: Weight for force prediction loss
  - **Important**: Usually, forces are more important and difficult to capture and thus a (magnitudes) higher force weight is used

### Dataset Configuration

- **`train_file`**: Path to training dataset (.xyz format)
- **`valid_file`**: Path to validation dataset (.xyz format)
- **`energy_key`**: Key for energy values in .xyz file (default: "REF_energy")
- **`forces_key`**: Key for force vectors in .xyz file (default: "REF_forces")
- **`E0s`**: Isolated atom energies method
  - `"isolated"`: Use isolated atom energies from dataset
  - `"average"`: Compute from training set averages

### SLURM Configuration

Adjust these based on your HPC cluster specifications:

```yaml
slurm:
  account: "your_account"          # Your SLURM account
  partition: "gpu_partition"       # GPU partition name
  time: "10:00:00"                 # Job time limit
  nodes: 1                         # Number of nodes
  cpus_per_task: 24                # CPUs (adjust to node specs)
  gres: "gpu:4"                    # GPU request (e.g., "gpu:4", "gpu:a100:2")
  mem: "200G"                      # Memory request
  venv_path: "$HOME/mace-venv/bin/activate"  # Path to your Python venv
```

## Dataset Format

MACE requires datasets in extended XYZ format. As extraction is highly origin specific, we provide an example structure here, more infomation about this data format can be found in the references.

Example structure: 

```
16
Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" Properties=species:S:1:pos:R:3 REF_energy=-123.456 REF_forces="0.1 0.2 0.3 -0.1 -0.2 -0.3 ..." pbc="T T T"
C 0.0 0.0 0.0
H 1.0 0.0 0.0
...
```

Key fields:
- `Lattice`: Simulation box dimensions (for periodic systems)
- `Properties`: Column definitions (species, positions)
- `REF_energy`: Total energy of the structure
- `REF_forces`: Force vector for each atom (space-separated)
- `pbc`: Periodic boundary conditions

## Output Files

### During Training
- `ckpt_dir/model_name_run-123_epoch-XX.pt`: Checkpoints at each epoch
- `log_dir/train.log`: Training progress logs
- `results_dir/*_train.png`: Loss curves

### After Training
- `model_dir/model_name.model`: Final trained model (deployable)
- `model_dir/model_name_compiled.model`: Compiled model (faster inference)
- `results_dir/`: Final training metrics and plots

## Monitoring Training

### Local Training
Output is printed to terminal in real-time.

### SLURM Training
After submission, you'll receive a job ID to monitor and control the job, how to exactly do this is well documented. 


### Using Trained Models
Load trained models for inference:

```python
from mace.calculators import MACECalculator
import ase.io

# Load model
calc = MACECalculator(model_paths='model_dir/model_name.model', device='cuda')

# Use with ASE
atoms = ase.io.read('structure.xyz')
atoms.calc = calc
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```


## References

- MACE paper: Batatia et al., "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields" (2022)
- MACE GitHub: https://github.com/ACEsuit/mace
- Extended XYZ format: https://wiki.fysik.dtu.dk/ase/ase/io/formatoptions.html#extxyz


## License

This pipeline is provided as-is for research and educational purposes. The MACE software has its own license (see MACE repository).

---

**Author**: Arno Schnizler  
**Institution**: Department of Computational Biotechnology, RWTH Aachen University  
