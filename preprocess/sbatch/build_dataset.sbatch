#!/bin/bash
#SBATCH --job-name=preproc_v3
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=debug
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/preprocess/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/preprocess/results/slurm_%j.err

cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u preprocess/scripts/build_dataset.py
echo "JOB_DONE"
