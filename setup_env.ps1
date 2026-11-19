# NeRF Frequency Encoding Environment Setup for Windows (PowerShell)
# Usage: .\setup_env.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== NeRF Frequency Encoding Environment Setup (Windows) ===" -ForegroundColor Cyan

# 1. Check Python executable
$pythonCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonCmd = "py"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
} else {
    Write-Error "Python was not found on PATH. Please install Python 3.11 or 3.12 from python.org or via winget."
    exit 1
}

$pyVersion = & $pythonCmd --version 2>&1
Write-Host "Detected Python: $pyVersion" -ForegroundColor Green

if ($pyVersion -match "3\.14") {
    Write-Warning "Python 3.14 lacks official PyTorch pre-built binary wheels. If installation fails, please install Python 3.11 or 3.12."
}

# 2. Create virtual environment
$venvDir = ".venv-nerf"
if (-not (Test-Path $venvDir)) {
    Write-Host "Creating virtual environment at $venvDir..." -ForegroundColor Yellow
    & $pythonCmd -m venv $venvDir
} else {
    Write-Host "Virtual environment $venvDir already exists." -ForegroundColor Green
}

$venvPython = Join-Path $venvDir "Scripts\python.exe"
$venvPip = Join-Path $venvDir "Scripts\pip.exe"

# 3. Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Yellow
& $venvPython -m pip install --upgrade pip

# 4. Install PyTorch with CUDA 12.4 support
Write-Host "Installing PyTorch with CUDA 12.4 support..." -ForegroundColor Yellow
try {
    & $venvPip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
} catch {
    Write-Warning "CUDA wheel installation encountered an issue; attempting default PyTorch wheels..."
    & $venvPip install torch torchvision
}

# 5. Install requirements
Write-Host "Installing repository dependencies from requirements.txt..." -ForegroundColor Yellow
& $venvPip install -r requirements.txt

# 6. Verify environment
Write-Host "`nVerifying installation..." -ForegroundColor Cyan
& $venvPython -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'Running on CPU (CUDA unavailable or no compatible GPU detected)')"

Write-Host "`n=== Setup Complete ===" -ForegroundColor Cyan
Write-Host "To activate the environment in PowerShell, run:" -ForegroundColor Green
Write-Host "  .\$venvDir\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "To run tests:" -ForegroundColor Green
Write-Host "  pytest tests/ -v" -ForegroundColor White
