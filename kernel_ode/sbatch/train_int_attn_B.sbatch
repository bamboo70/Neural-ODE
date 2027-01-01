#!/bin/bash
# int_attn 完整训练 B：stage2 + final_eval（依赖 A 的 ckpt_stage1.pt）
#SBATCH --job-name=kode_attn_B
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=12:00:00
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

python -u kernel_ode/scripts/train.py --stage 2 --tag int_attn --attn
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
exit $rc
