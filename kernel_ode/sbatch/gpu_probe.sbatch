#!/bin/bash
# GPU 健康冒烟：nvidia-smi + torch CUDA 张量，5 分钟 debug（现场验证候选节点）
#SBATCH --job-name=kode_gpuprobe
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=debug
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
nvidia-smi -L
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u -c "import torch; print('torch', torch.__version__); print('cuda_avail', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0)); x = torch.randn(1024, 1024, device='cuda'); y = x @ x; torch.cuda.synchronize(); print('matmul_ok', float(y.sum()))"
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
