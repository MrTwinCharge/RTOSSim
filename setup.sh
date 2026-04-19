#!/usr/bin/env bash
# setup.sh — one-shot install for WSL / Linux.
#
# Installs everything racesim needs into your current Python (no venv).
# Assumes python3 >= 3.10 is already on the system.
#
# Usage:
#   cd racesim
#   bash setup.sh
#
# If you get "externally-managed-environment" errors, re-run with:
#   bash setup.sh --break-system-packages

set -e

BREAK_FLAG=""
if [[ "$1" == "--break-system-packages" ]]; then
    BREAK_FLAG="--break-system-packages"
fi

echo "=== racesim WSL setup ==="
echo

# 1. Python version check
PY_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Python: $PY_VERSION"
if [[ $(echo "$PY_VERSION < 3.10" | bc) -eq 1 ]]; then
    echo "ERROR: Python 3.10+ required, got $PY_VERSION"
    echo "On Ubuntu: sudo apt install python3.11 python3.11-dev python3-pip"
    exit 1
fi

# 2. System deps for matplotlib GUI on WSL
echo
echo "=== Installing system deps for GUI (tkinter) ==="
if ! python3 -c "import tkinter" 2>/dev/null; then
    echo "tkinter not found — installing python3-tk"
    sudo apt-get update -qq
    sudo apt-get install -y python3-tk
else
    echo "tkinter already available"
fi

# 3. Upgrade pip
echo
echo "=== Upgrading pip ==="
python3 -m pip install $BREAK_FLAG --upgrade pip

# 4. Install racesim + core deps
echo
echo "=== Installing racesim (editable) ==="
python3 -m pip install $BREAK_FLAG -e .

# 5. Training deps
echo
echo "=== Installing training deps ==="
python3 -m pip install $BREAK_FLAG \
    "stable-baselines3[extra]" \
    torch \
    tensorboard \
    matplotlib \
    pillow

# 6. Optional: video recording
echo
echo "=== Installing optional video deps (for live_view.py --save) ==="
python3 -m pip install $BREAK_FLAG imageio imageio-ffmpeg || {
    echo "WARN: imageio install failed — live_view.py --save won't work, but everything else will"
}

# 7. GPU check
echo
echo "=== GPU check ==="
python3 -c "
import torch
if torch.cuda.is_available():
    print(f'CUDA available: {torch.cuda.get_device_name(0)}')
else:
    print('CUDA NOT available — training will use CPU (slow)')
    print('If you have an NVIDIA GPU on Windows, install the CUDA-enabled torch:')
    print('  pip install torch --index-url https://download.pytorch.org/whl/cu121 --force-reinstall')
"

# 8. Run smoke test to verify
echo
echo "=== Running test_smoke.py ==="
python3 test_smoke.py

echo
echo "=== Setup complete ==="
echo "Next steps:"
echo "  python3 baseline_check.py                               # see FSM baseline"
echo "  python3 live_view.py --fsm-only --difficulty easy       # watch FSM drive"
echo "  python3 train.py --timesteps 100000 --num-envs 8 \\"
echo "                   --no-dr --name sanity                   # 5-10 min training"
echo "  python3 live_view.py runs/sanity/final.zip --loop       # watch trained policy"
