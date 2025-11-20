#!/usr/bin/env python3

"""
MACE Training Execution Script

This script handles the execution of MACE model training in two modes:
1. Local mode (CPU): For testing or small-scale training on local machine
2. SLURM mode (GPU): For production training on HPC cluster utilizing GPUs

Usage:
    python run_train.py --config CONFIGS/model_config.yaml --device [local|slurm]
"""

import os
import sys
import subprocess
import argparse
import yaml
import tempfile
import logging
from pathlib import Path


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Run MACE training with local or SLURM execution"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Configuration YAML file (e.g., CONFIGS/model_config.yaml)",
    )
    parser.add_argument(
        "--device",
        required=True,
        choices=["local", "slurm"],
        help="Execution mode: local (CPU) or slurm (GPU cluster)",
    )
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    # Check if config path is relative, prepend CONFIGS directory if needed
    if not os.path.isabs(config_path) and not config_path.startswith("CONFIGS/"):
        config_path = f"CONFIGS/{config_path}"

    if not Path(config_path).exists():
        print(f"Error: Configuration file '{config_path}' not found.")
        sys.exit(1)

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file '{config_path}': {e}")
        sys.exit(1)


def load_slurm_config():
    """Load SLURM configuration"""
    slurm_config_path = "CONFIGS/slurm_config"
    if not Path(slurm_config_path).exists():
        print(f"Error: SLURM configuration file '{slurm_config_path}' not found.")
        print("Please run read_master_write_config.py first to generate config files.")
        sys.exit(1)

    try:
        with open(slurm_config_path, "r") as f:
            return f.read()
    except Exception as e:
        print(f"Error reading SLURM configuration: {e}")
        sys.exit(1)


def check_files(config):
    """Check if required dataset files exist"""
    required_files = []

    # Check training and validation files from config
    if "train_file" in config:
        required_files.append(config["train_file"])
    if "valid_file" in config:
        required_files.append(config["valid_file"])

    missing = []
    for file in required_files:
        if not Path(file).exists():
            missing.append(file)

    if missing:
        print(f"Error: Missing required dataset files:")
        for f in missing:
            print(f"  - {f}")
        return False

    return True


def create_output_dirs(config):
    """Create output directories if they don't exist"""
    dirs = [
        config.get("model_dir", "model_dir"),
        config.get("log_dir", "log_dir"),
        config.get("checkpoints_dir", "ckpt_dir"),
        config.get("results_dir", "results_dir"),
    ]

    for dir_name in dirs:
        dir_path = Path(dir_name)
        dir_path.mkdir(exist_ok=True, parents=True)

    print(f"Created/verified output directories")


def train_mace(config_file_path):
    """Train MACE using direct function call"""
    try:
        from mace.cli.run_train import main as mace_run_train_main
    except ImportError as e:
        print(f"Error: Could not import MACE training function: {e}")
        print(
            "Make sure MACE is properly installed and available in your Python environment."
        )
        return False

    try:
        # Clear existing logging handlers
        logging.getLogger().handlers.clear()

        # Set up sys.argv for MACE training
        original_argv = sys.argv.copy()
        sys.argv = ["mace_run_train", "--config", config_file_path]

        print(f"Starting MACE training with config: {config_file_path}")
        print("=" * 80)

        # Call MACE training function directly
        mace_run_train_main()

        print("=" * 80)
        print("MACE training completed successfully!")
        return True

    except Exception as e:
        print(f"Error during MACE training: {e}")
        return False
    finally:
        # Restore original sys.argv
        sys.argv = original_argv


def run_local_training(config_path, config):
    """Run training locally using CPU"""
    print("Running MACE training locally (CPU mode)...")
    print("=" * 60)

    # Create a modified config for CPU execution
    cpu_config = config.copy()
    cpu_config["device"] = "cpu"

    # Create temporary config file for CPU execution
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(cpu_config, f)
        temp_config_path = f.name

    try:
        # Train using direct function call
        success = train_mace(temp_config_path)
        return success

    finally:
        # Clean up temporary config file
        try:
            os.unlink(temp_config_path)
        except:
            pass


def create_slurm_script(config_path, config, slurm_config):
    """Create SLURM job script"""
    # Ensure GPU device in config for SLURM
    gpu_config = config.copy()
    gpu_config["device"] = "cuda"

    # Create temporary config file for GPU execution
    temp_config_path = f"temp_gpu_config_{os.getpid()}.yaml"
    with open(temp_config_path, "w") as f:
        yaml.dump(gpu_config, f)

    # SLURM script with direct function call approach
    slurm_script = f"""#!/usr/local_rwth/bin/zsh

{slurm_config}

# Change to the job directory
cd {os.getcwd()}

# Run the training using Python with the direct function call
echo "Starting MACE training with SLURM..."
python3 -c "
import sys
import logging
from mace.cli.run_train import main as mace_run_train_main

def train_mace(config_file_path):
    logging.getLogger().handlers.clear()
    sys.argv = ['mace_run_train', '--config', config_file_path]
    mace_run_train_main()

train_mace('{temp_config_path}')
"

# Clean up temporary config file
rm -f {temp_config_path}

echo "SLURM job completed!"
"""

    return slurm_script, temp_config_path


def run_slurm_training(config_path, config):
    """Submit training job to SLURM"""
    print("Submitting training job to SLURM...")
    print("=" * 60)

    # Load SLURM configuration
    slurm_config = load_slurm_config()

    # Create SLURM script
    slurm_script, temp_config_path = create_slurm_script(
        config_path, config, slurm_config
    )

    # Write SLURM script to file
    slurm_script_path = f"slurm_job_{os.getpid()}.sh"
    with open(slurm_script_path, "w") as f:
        f.write(slurm_script)

    try:
        # Submit job to SLURM
        cmd = ["sbatch", slurm_script_path]
        print(f"Running command: {' '.join(cmd)}")

        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"SLURM job submitted successfully!")
        print(f"Job output: {result.stdout.strip()}")

        # Extract job ID for monitoring
        job_output = result.stdout.strip()
        if "Submitted batch job" in job_output:
            job_id = job_output.split()[-1]
            print(f"\nJob ID: {job_id}")
            print(f"Monitor job with: squeue -j {job_id}")
            print(f"View job output with: tail -f slurm-{job_id}.out")

        return True

    except subprocess.CalledProcessError as e:
        print(f"Error submitting SLURM job: {e}")
        print(f"Error output: {e.stderr}")
        return False
    except FileNotFoundError:
        print("Error: sbatch command not found. Make sure you're on a SLURM cluster.")
        return False
    finally:
        # Clean up SLURM script file
        try:
            os.unlink(slurm_script_path)
        except:
            pass


def main():
    print("=" * 60)
    print("MACE Training Script")
    print("=" * 60)

    # Parse arguments
    args = parse_arguments()

    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from: {args.config}")
    print(f"Execution mode: {args.device}")
    print()

    # Check prerequisites
    if not check_files(config):
        sys.exit(1)

    # Create output directories
    create_output_dirs(config)
    print()

    # Run training based on device mode
    if args.device == "local":
        success = run_local_training(args.config, config)
    elif args.device == "slurm":
        success = run_slurm_training(args.config, config)
    else:
        print(f"Error: Unknown device mode '{args.device}'")
        sys.exit(1)

    if success:
        print(f"\n Training workflow completed successfully on {args.device}!")
    else:
        print(f"\n Training workflow failed on {args.device}!")
        sys.exit(1)


if __name__ == "__main__":
    main()
