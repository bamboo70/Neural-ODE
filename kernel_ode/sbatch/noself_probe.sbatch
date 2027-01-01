#!/bin/bash
# noself 核审问补跑（A 节已加无自项防护），CPU
#SBATCH --job-name=kode_nsprobe
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=debug
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u kernel_ode/scripts/probe_kernels.py \
  --run /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_noself
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
