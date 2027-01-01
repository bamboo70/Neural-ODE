#!/bin/bash
# int_attn 冒烟：全课程缩短步数，验证 δ 注意力接线（无 NaN、attn 分量、loss 健康）
#SBATCH --job-name=kode_attn_smk
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=03:00:00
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

python -u kernel_ode/scripts/train.py --stage all --tag int_attn_smoke --attn \
  --stage0a-steps 30 --stage0b-steps 30 --stage1-steps 30 --stage2-steps 10
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
exit $rc
