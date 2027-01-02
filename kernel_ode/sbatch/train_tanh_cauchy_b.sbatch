#!/bin/bash
# tanh 收口版 cauchy 核无 δ 版 Job B：阶段 2（val 整段 rollout RMSE 早停）+ final_eval（test+val 轨迹），tag=tanh_cauchy
#SBATCH --job-name=kode_tc_b
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u kernel_ode/scripts/train.py --stage 2 --tag tanh_cauchy --kernel cauchy --sigma0 15.0
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
