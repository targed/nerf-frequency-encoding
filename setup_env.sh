#!/usr/bin/env bash
set -euo pipefail

echo "=== NeRF Frequency Encoding Environment Setup ==="

# Check pyenv for Python 3.12 if system is 3.14
CURRENT_PY=$(python3 --version 2>&1 | awk '{print $2}')
echo "Detected system Python version: $CURRENT_PY"

TARGET_PY="python3"
if [[ "$CURRENT_PY" == 3.14* ]]; then
    if command -v pyenv >/dev/null 2>&1; then
        echo "System Python 3.14 lacks PyTorch wheels. Checking pyenv for Python 3.12..."
        if ! pyenv versions --bare | grep -E '^3\.12' >/dev/null 2>&1; then
            echo "Installing Python 3.12.9 via pyenv..."
            pyenv install 3.12.9
        fi
        PY312_PATH="$(pyenv root)/versions/$(pyenv versions --bare | grep -E '^3\.12' | tail -n 1)/bin/python"
        TARGET_PY="$PY312_PATH"
    fi
fi

VENV_DIR=".venv-nerf"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR using $TARGET_PY..."
    "$TARGET_PY" -m venv "$VENV_DIR"
fi

echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing PyTorch with CUDA support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 || pip install torch torchvision

echo "Installing requirements..."
pip install -r requirements.txt

echo "Verifying environment..."
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'Running on CPU')"

echo "=== Setup Complete ==="
