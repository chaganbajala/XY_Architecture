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
#SBATCH -J SN
#
# Queue (Partition):
#SBATCH --partition=gpu
#
# Process management (number of parallel executions is specified using the --array option):
#     * possible formats: `--array=0-9`, `--array=1,3,5,7`, `--array=1-7:2`
#     * reduce maximum number of simultaneously running tasks using a "%" separator (e.g. `--array=0-9%4`)
#     * to start only one instance, use --array=0 or (better) leave the --array option away completely
#SBATCH --array=0
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1                # specify number of GPUs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#
# Explicitly specify memory requirement (default is maximum available on node):
#SBATCH --mem=64GB
#
# Wall clock limit:
#SBATCH --time=7-00:00:00
#
# Configure notification via mail:
##SBATCH --mail-type=none
##SBATCH --mail-user=<name>@mpl.mpg.de

## scripts=("SN5x5.py" "SN6x6.py" "SN8x8.py" "SN10x10.py")

conda activate jaxlab
## srun python -u ${scripts[$SLURM_ARRAY_TASK_ID]}
srun python -u irirs_test_cl.py