#!/bin/bash
# int_attn 完整训练 A：0a/0b/stage1（--attn；δ 0a/0b 冻结、stage1 起训练 + 开门费）
#SBATCH --job-name=kode_attn_A
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=20:00:00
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

rcsum=0
python -u kernel_ode/scripts/train.py --stage 0 --tag int_attn --attn
rc=$?; rcsum=$((rcsum + rc)); echo "==== stage0 rc=$rc ===="
python -u kernel_ode/scripts/train.py --stage 1 --tag int_attn --attn
rc=$?; rcsum=$((rcsum + rc)); echo "==== stage1 rc=$rc ===="
echo "SBATCH_SCRIPT_END rc=$rcsum"
exit $rcsum
