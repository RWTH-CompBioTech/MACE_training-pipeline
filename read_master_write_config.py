#!/usr/bin/env python3

"""
MACE Pipeline Configuration Manager

This script reads the master_config.yaml and writes its contents to the respective
individual config files read by the MACE training framework and SLURM job scheduler.

It also cleans up previous run artifacts to ensure a fresh start for new experiments.

Usage:
    python read_master_write_config.py

Requirements:
    - master_config.yaml in the same directory
    - CONFIGS/ subdirectory (will be created if it doesn't exist)
"""

import yaml
import shutil
import glob
from pathlib import Path


def clean_previous_run():
    """Remove directories and files from previous MACE runs"""
    base_dir = Path(__file__).parent

    # Directories to clean
    dirs_to_clean = ["ckpt_dir", "log_dir", "model_dir", "results_dir"]

    # Files to clean (output files)
    output_files = glob.glob(str(base_dir / "output_*.txt"))

    print("Cleaning previous run artifacts...")

    # Remove directories
    for dir_name in dirs_to_clean:
        dir_path = base_dir / dir_name
        if dir_path.exists():
            shutil.rmtree(dir_path)
            print(f"  Removed directory: {dir_name}")

    # Remove output files
    for output_file in output_files:
        try:
            Path(output_file).unlink()
            print(f"  Removed file: {Path(output_file).name}")
        except FileNotFoundError:
            pass

    if not any(Path(base_dir / d).exists() for d in dirs_to_clean) and not output_files:
        print("  No artifacts to clean")


def write_configs():
    """Read master config and write individual config files"""
    base_dir = Path(__file__).parent
    config_dir = base_dir / "CONFIGS"
    master_config = base_dir / "master_config.yaml"

    # Create CONFIGS directory if it doesn't exist
    config_dir.mkdir(exist_ok=True)

    # Load master config
    print("\n  Reading master configuration...")
    with open(master_config, "r") as f:
        cfg = yaml.safe_load(f)

    print("  Writing individual config files...")

    # 1. Write model_config.yaml (used by MACE training script)
    with open(config_dir / "model_config.yaml", "w") as f:
        yaml.dump(cfg["model"], f, default_flow_style=False)
    print("  Written: CONFIGS/model_config.yaml")

    # 2. Write slurm_config (used for SLURM job submission)
    slurm = cfg["slurm"]
    slurm_template = f"""#SBATCH --account={slurm['account']}
#SBATCH --partition={slurm['partition']}
#SBATCH --job-name={slurm['job_name']}
#SBATCH --time={slurm['time']}
#SBATCH --nodes={slurm['nodes']}
#SBATCH --ntasks-per-node={slurm['ntasks_per_node']}
#SBATCH --cpus-per-task={slurm['cpus_per_task']}
#SBATCH --gres={slurm['gres']}
#SBATCH --mem={slurm['mem']}

source {slurm['venv_path']}
module load {slurm['python_module']}
"""
    with open(config_dir / "slurm_config", "w") as f:
        f.write(slurm_template)
    print("  Written: CONFIGS/slurm_config")


def main():
    print("=" * 60)
    print("MACE Pipeline Experiment Setup")
    print("=" * 60)

    # Step 1: Clean previous run artifacts
    clean_previous_run()

    # Step 2: Write new configuration files
    write_configs()

    print("\n" + "=" * 60)
    print("Old experiments have been cleaned and master configuration has been parsed.")
    print(
        "Training accoring to your configs can be started: python run_train.py --config CONFIGS/model_config.yaml --device [local|slurm]"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()
