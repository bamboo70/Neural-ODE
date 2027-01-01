#!/bin/bash
# v4 权重形式选择：粗桶+帧加权+远邻 z 检验（纯 numpy，无训练模型）
#SBATCH --job-name=kode_ifstat4
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=02:00:00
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

python -u kernel_ode/scripts/stat_interaction_form4.py \
  --run kernel_ode/results/run_base \
  --split kernel_ode/results/run_int_attn/split.json \
  --out-base kernel_ode/results/interaction_form4
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
exit $rc
