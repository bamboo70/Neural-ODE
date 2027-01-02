#!/bin/bash
# tanh 收口版 cauchy 核无 δ 版 Job A：阶段 0a+0b（--stage 0）+ 阶段 1（val 早停），tag=tanh_cauchy
# 与 run_base_cauchy 同课程同 seed 同超参，仅末层隐层 SiLU→tanh（模型输出有界，修 21/38 爆炸）
#SBATCH --job-name=kode_tc_a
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
python -u kernel_ode/scripts/train.py --stage 0 --tag tanh_cauchy --kernel cauchy --sigma0 15.0
rc=$?
if [ $rc -ne 0 ]; then
  echo "SBATCH_SCRIPT_END rc=$rc (stage 0 failed)"
  exit $rc
fi
python -u kernel_ode/scripts/train.py --stage 1 --tag tanh_cauchy --kernel cauchy --sigma0 15.0
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
