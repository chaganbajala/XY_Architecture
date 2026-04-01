#! /bin/bash -l
#
# This file is a sample batch script for "embarrassingly parallel" CPU applications via Slurm's job array mechanism.
# For more information on job arrays, see: https://slurm.schedmd.com/job_array.html
#
# Standard output and error:
#SBATCH -o ./results/tjob_%A_%a_out.txt
#SBATCH -e ./errors/job_%A_%a_err.txt
#
# Initial working directory:
#SBATCH -D ./
#
# Job Name:
#SBATCH -J LocalLat
#
# Queue (Partition):
#SBATCH --partition=gpu
#
# Process management (number of parallel executions is specified using the --array option):
#     * possible formats: `--array=0-9`, `--array=1,3,5,7`, `--array=1-7:2`
#     * reduce maximum number of simultaneously running tasks using a "%" separator (e.g. `--array=0-9%4`)
#     * to start only one instance, use --array=0 or (better) leave the --array option away completely
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2               # specify number of GPUs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#
# Explicitly specify memory requirement (default is maximum available on node):
#SBATCH --mem=90GB
#
# Wall clock limit:
#SBATCH --time=7-00:00:00
#
# Configure notification via mail:
##SBATCH --mail-type=none
##SBATCH --mail-user=<name>@mpl.mpg.de

scripts=("LCL1h6x6.py" "LCL1h6x61h3x3.py" "LCL1h6x61h3x3s2x2.py" "LCL1h6x61h3x3s3x3.py" "LCL1h6x6s2x2.py" "LCL1h6x6s2x21h3x3s2x2.py" "LCL1h6x6s3x3.py" "LCL1h6x6s3x31h3x3s2x2.py")

conda activate jaxlab
srun python -u ${scripts[$SLURM_ARRAY_TASK_ID]}
## srun python -u all5x5lattice.py
