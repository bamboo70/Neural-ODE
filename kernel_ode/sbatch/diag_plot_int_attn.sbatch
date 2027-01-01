#!/bin/bash
# int_attn 诊断 + F/R 图 + 轨迹指标（读 run_int_attn 已训好的 ckpt，不训练）
#SBATCH --job-name=kode_attn_diag
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=06:00:00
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

rcsum=0
python -u kernel_ode/scripts/diag_attn_rollout.py --run kernel_ode/results/run_int_attn --stages 1 2 --flights 11 21 43 46 --device cuda
rc=$?; rcsum=$((rcsum + rc)); echo "==== diag rc=$rc ===="

python -u kernel_ode/scripts/plot_rollout_demo4_data.py --run kernel_ode/results/run_int_attn --stages 1 2 --flights 11 21 43 46 --device cuda
rc=$?; rcsum=$((rcsum + rc)); echo "==== F_plot rc=$rc ===="

python -u kernel_ode/scripts/plot_rollout_centroid_demo4.py --run kernel_ode/results/run_int_attn --stages 1 2 --flights 9 11 21 22 32 38 43 46 --device cuda
rc=$?; rcsum=$((rcsum + rc)); echo "==== R_plot rc=$rc ===="

python -u kernel_ode/scripts/eval_traj.py --traj-dir kernel_ode/results/run_int_attn/trajectories
rc=$?; rcsum=$((rcsum + rc)); echo "==== eval_traj rc=$rc ===="

echo "SBATCH_SCRIPT_END rc=$rcsum"
exit $rcsum
