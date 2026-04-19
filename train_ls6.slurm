#!/bin/bash
#SBATCH -J racesim_train
#SBATCH -o /work/11106/av38674/ls6/racesim/logs/racesim_%j.out
#SBATCH -e /work/11106/av38674/ls6/racesim/logs/racesim_%j.err
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:45:00
#SBATCH -A CCR26004
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=av38674@utexas.edu

set -e

module load python3
module load cuda

cd /work/11106/av38674/ls6/racesim
source .venv/bin/activate

echo "=============================="
echo "Job start: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python3) ($(python3 --version))"
echo "=============================="
nvidia-smi
echo "=============================="

# Preflight smoke test — abort fast if env broken
echo "Preflight..."
python3 test_smoke.py || { echo "SMOKE FAILED — aborting"; exit 1; }
echo "Preflight OK"
echo "=============================="

# Main training
python3 train.py \
    --timesteps 10000000 \
    --num-envs 32 \
    --jagged \
    --difficulty medium \
    --corridor-ft 3 \
    --device cpu \
    --name ls6_run2

echo "=============================="
echo "Job end: $(date)"
echo "=============================="
