#!/bin/bash
# Created by the University of Melbourne job script generator for SLURM
# Mon Jan 08 2024 21:45:49 GMT+1100 (Australian Eastern Daylight Time)

# Partition for the job:
#SBATCH --partition=fos-gpu-l40s
#SBATCH --qos=fos

# Multithreaded (SMP) job: must run on one node 
#SBATCH --nodes=1

# The name of the job:
#SBATCH --job-name="knot-theory"

# The project ID which this job should run under:
#SBATCH --account="punim2163"

# Maximum number of tasks/CPU cores used by the job:
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12

# Number of GPUs requested per node:
#SBATCH --gres=gpu:1
# The amount of memory in megabytes per node:
#SBATCH --mem=100000

# Use this email address:
# #SBATCH --mail-user=mpetschack@student.unimelb.edu.au

# Send yourself an email when the job:
# aborts abnormally (fails)
# #SBATCH --mail-type=FAIL
# begins
# #SBATCH --mail-type=BEGIN
# ends successfully
# #SBATCH --mail-type=END

# The maximum running time of the job in days-hours:mins:sec
#SBATCH --time=7-0:0:00

# check that the script is launched with sbatch
if [ "x$SLURM_JOB_ID" == "x" ]; then
   echo "You need to submit your job to the queuing system with sbatch"
   exit 1
fi

# Run the job from the directory where it was launched (default)

# The modules to load:
module load CUDA/12.4.1
module load GCCcore/13.3.0
module load XZ/5.4.5
module load Python/3.14.2

# The job command(s):
source ./venv/bin/activate
CUDA_LAUNCH_BLOCKING=1 accelerate launch --config-file ./accelerate-config.yaml ./core/main.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s