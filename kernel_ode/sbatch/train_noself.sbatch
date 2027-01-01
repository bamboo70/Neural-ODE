#!/bin/bash
# 无自项消融：use_self_term=False（alpha 不建不训不计算），四阶段全量 + final_eval，tag=noself
#SBATCH --job-name=kode_noself
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=14:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH -w node010
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u kernel_ode/scripts/train.py --stage all --tag noself --no-self-term
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
