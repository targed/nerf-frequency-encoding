# Optimizing NeRF Image Encoding from Image Frequency Content

[![Tests](https://img.shields.io/badge/pytest-40%20passed-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)]()

Research codebase for **CS 5404**: *"Optimizing Neural Radiance Field Image Encoding from Image Frequency Content"*.

---

## 1. Project Overview & Research Hypothesis

Neural Radiance Fields (NeRF, Mildenhall et al., 2020) synthesize photorealistic novel views by approximating continuous 5D scene representations with a multilayer perceptron (MLP). Because standard coordinate MLPs suffer from spectral bias (Rahaman et al., 2019)—learning low frequencies much faster than high frequencies—NeRF projects spatial coordinates $\mathbf{x} \in \mathbb{R}^3$ into a higher-dimensional space using a fixed **dyadic geometric sequence**:

$$\gamma(\mathbf{x}) = \left[ \mathbf{x}, \sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}) \right]$$

While effective, fixed dyadic octave scaling is independent of the scene's actual frequency characteristics. Scenes with dominant mid-frequency textures or concentrated high-frequency spectra receive the same rigid octave progression as smooth, low-frequency scenes.

### Research Hypothesis
By analyzing the **empirical 2D Fourier power spectral density (PSD)** of the input training views and adaptively sampling carrier frequencies $[\omega_0, \omega_1, \dots, \omega_{L-1}]$ via continuous inverse transform sampling (CDF inversion), NeRF can allocate representational capacity where the scene's spatial frequency content actually resides.

```
                          [ Training Images ]
                                   │
                                   ▼
                       2D Fast Fourier Transform (FFT)
                                   │
                                   ▼
                     Radial Power Spectral Density (PSD)
                                   │
                                   ▼
                   Continuous Inverse Transform Sampling
                                   │
                                   ▼
                Empirical Carrier Frequencies [ω₀, ..., ωₗ₋₁]
                                   │
                                   ▼
               PositionalEncoder: sin(ωᵢ π x), cos(ωᵢ π x)
                                   │
                                   ▼
                            NeRF Coordinate MLP
```

---

## 2. Repository Architecture

```text
Project/nerf-frequency-encoding/
├── .devcontainer/
│   └── devcontainer.json         # VS Code Dev Container config (PyTorch + CUDA 12.4)
├── configs/
│   ├── default.txt               # Baseline: dyadic geometric frequency bands (2^0 .. 2^9)
│   └── custom_frequency.txt      # Adaptive: empirical FFT frequency sampling
├── data/
│   └── tiny_lego/                # Bundled synthetic Blender scene (100x100 resolution)
├── src/
│   ├── __init__.py
│   ├── encoding.py               # Flexible PositionalEncoder (dyadic & arbitrary carriers)
│   ├── frequency_analysis.py     # Math seam: 2D FFT, radial PSD, CDF inverse sampling
│   ├── load_blender.py           # Blender dataset loader & spherical orbit camera generator
│   ├── model.py                  # NeRF MLP architecture with skip connections
│   └── rendering.py              # Stratified & hierarchical volume rendering pipeline
├── tests/
│   ├── test_dataset.py           # Blender data loading & camera pose tests
│   ├── test_encoding.py          # PositionalEncoder shape, device & gradient tests
│   ├── test_frequency.py         # FFT, radial PSD & inverse sampling math tests
│   ├── test_model.py             # NeRF MLP forward pass & volume rendering tests
│   └── test_smoke_train.py       # End-to-end training & evaluation integration tests
├── evaluate.py                   # Novel view synthesis, PSNR / SSIM evaluation script
├── push_to_github.sh             # GitHub CLI repo creation & push automation script
├── pytest.ini                    # Pytest configuration
├── requirements.txt              # Production and testing dependencies
├── setup_env.ps1                 # Windows PowerShell environment bootstrap script
├── setup_env.sh                  # Linux / macOS environment bootstrap script
└── train.py                      # Main training pipeline with ConfigArgParse
```

### Module Responsibilities
- **`src/encoding.py`**: Houses `PositionalEncoder`. Supports default dyadic octaves ($2^k$) as well as arbitrary user-defined carrier frequency bands $(\omega_k)$. Handles arbitrary tensor batch shapes with full autograd gradient flow.
- **`src/frequency_analysis.py`**: Contains the **math seam** for frequency extraction from training views. Implements RGB-to-grayscale conversion, 2D FFT with `torch.fft.fftshift`, radial PSD binning, and continuous inverse transform sampling from the empirical cumulative distribution function (CDF).
- **`src/load_blender.py`**: Loads Blender synthetic datasets (`transforms_train.json`, `transforms_val.json`, `transforms_test.json`), extracts camera intrinsics $(H, W, f)$, composites alpha channels, and computes continuous spherical camera paths for spiral / 360° rendering.
- **`src/model.py` & `src/rendering.py`**: Full NeRF implementation. Includes 8-layer coordinate MLP backbone with skip connection at layer 4, density $\sigma$ output, viewing-direction conditioning, stratified coarse ray sampling, hierarchical fine sampling (`sample_pdf`), and alpha-composited volume rendering (`render_rays`).
- **`train.py`**: Config-driven training loop supporting batch ray generation, learning rate scheduling with exponential decay, periodical checkpointing, and automatic device fallback (CUDA / CPU).
- **`evaluate.py`**: Evaluation pipeline calculating quantitative novel-view metrics (**PSNR** and **SSIM**) across test views and rendering ground-truth vs. prediction comparisons.

---

## 3. Math Seam Guide (For Research & Teammate Extensions)

The mathematical seam for computing and experimenting with carrier frequencies is isolated in:
📂 **[`src/frequency_analysis.py`](src/frequency_analysis.py)**

### Current Empirical Sampling Pipeline
1. **Grayscale Conversion**:
   $$\bar{I}(x, y) = 0.2989 R + 0.5870 G + 0.1140 B$$
2. **2D Discrete Fourier Transform**:
   $$F(u, v) = \sum_{x=0}^{H-1} \sum_{y=0}^{W-1} \bar{I}(x, y) e^{-j 2\pi \left(\frac{ux}{H} + \frac{vy}{W}\right)}$$
3. **Power Spectral Density**:
   $$P(u, v) = |F(u, v)|^2$$
4. **Radial Binning & PSD**:
   For integer radius $r = \lfloor \sqrt{u^2 + v^2} \rfloor$, the radial profile is:
   $$\text{PSD}(r) = \frac{1}{|\mathcal{S}_r|} \sum_{(u, v) \in \mathcal{S}_r} P(u, v)$$
5. **Continuous Inverse Transform Sampling**:
   We compute the discrete cumulative distribution $F(r) = \sum_{k=0}^r \text{PSD}(k) / \sum_k \text{PSD}(k)$. For $N$ frequencies, we evaluate quantiles $u_i = \frac{i + 0.5}{N}$ and find continuous carrier frequencies $\omega_i$ via piecewise linear interpolation of the inverse CDF $F^{-1}(u_i)$.

### How to Implement Alternative Frequency Strategies
To test a new mathematical strategy (e.g., peak spectral selection, wavelet sub-band decomposition, Laplacian pyramid energy, or logarithmic quantiles):

1. **Add your function to `src/frequency_analysis.py`**:
   ```python
   def compute_my_custom_frequencies(images: torch.Tensor, num_freqs: int) -> torch.Tensor:
       """Custom frequency extraction algorithm.
       
       Args:
           images: Tensor of shape (N, H, W, 3) in [0, 1].
           num_freqs: Number of carrier frequencies to select.
           
       Returns:
           1D Tensor of shape (num_freqs,) containing carrier frequencies.
       """
       # Your custom math here
       return carrier_frequencies
   ```
2. **Register the method name in `compute_scene_frequencies`**:
   In `src/frequency_analysis.py`:
   ```python
   if method == "my_custom_method":
       return compute_my_custom_frequencies(images, num_freqs)
   ```
3. **Run training with the new method**:
   ```bash
   python train.py --encoding_type my_custom_method --num_freqs 10
   ```

---

## 4. Setup and Environment

This repository supports four cross-platform development workflows:
- **Option A (Recommended for VS Code)**: VS Code Dev Container (works across Windows, Linux, macOS)
- **Option B (Linux / macOS)**: Native virtual environment via `./setup_env.sh`
- **Option C (Windows PowerShell)**: Native virtual environment via `.\setup_env.ps1`
- **Option D (Windows WSL 2)**: Linux terminal inside Windows via `./setup_env.sh`

---

### Option A: VS Code Dev Container (Recommended for Teams)

The repository includes a ready-to-use Dev Container configuration (`.devcontainer/devcontainer.json`) based on the official `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime` container image. It provides identical environments and full NVIDIA GPU passthrough across Windows and Linux.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (ensure WSL 2 backend is selected on Windows).
2. Install the **Dev Containers** extension in VS Code (`ms-vscode-remote.remote-containers`).
3. Open this repository folder in VS Code.
4. When prompted, click **Reopen in Container** (or press `Ctrl+Shift+P` / `Cmd+Shift+P` and select `Dev Containers: Reopen in Container`).
5. VS Code will pull the PyTorch CUDA image and configure Python, Pytest, and dependencies automatically. You are ready to develop and run tests!

---

### Option B: Linux & macOS Native Setup

Run the automated environment setup script:
```bash
./setup_env.sh
source .venv-nerf/bin/activate
```
This script will:
1. Verify system Python and configure Python 3.12 if required.
2. Create the virtual environment `.venv-nerf`.
3. Install PyTorch with CUDA support.
4. Install all dependencies from `requirements.txt`.
5. Verify GPU/CPU compute capability.

---

### Option C: Native Windows Setup (PowerShell)

For Windows teammates who prefer running directly on Windows without Docker:

1. Open PowerShell in the repository directory.
2. If PowerShell script execution is restricted on your system, enable it for your user account:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
3. Run the automated Windows setup script:
   ```powershell
   .\setup_env.ps1
   ```
4. Activate the virtual environment:
   ```powershell
   .\.venv-nerf\Scripts\Activate.ps1
   ```
5. Run tests to verify the installation:
   ```powershell
   pytest tests/ -v
   ```

---

### Option D: Windows Subsystem for Linux (WSL 2)

If your teammate has WSL 2 installed on Windows:
1. Open your WSL Ubuntu terminal.
2. Navigate to your workspace and run:
   ```bash
   ./setup_env.sh
   source .venv-nerf/bin/activate
   pytest tests/ -v
   ```
WSL 2 provides direct access to the Windows NVIDIA driver and GPU acceleration.

---

> [!NOTE]
> If running on an NVIDIA GPU with a newer compute architecture (such as RTX 50-series / `sm_120`), the codebase automatically detects compute capability compatibility at runtime and safely falls back to CPU to prevent CUDA runtime crashes.

---

## 5. Quickstart & CLI Commands

### 1. Run Complete Test Suite
Verify that all 40 unit and integration tests pass:
```bash
pytest tests/ -v
```

### 2. Inspect Scene Frequency Distribution
Run the diagnostic CLI tool on the training views to inspect radial frequency content:
```bash
python -m src.frequency_analysis --data_dir data/tiny_lego --num_freqs 10 --method fft_empirical
```
This prints the computed radial power spectrum and continuous carrier frequencies.

### 3. Train Baseline NeRF (Dyadic Octaves)
Train the standard NeRF model using dyadic frequency bands $2^0, 2^1, \dots, 2^9$:
```bash
python train.py --config configs/default.txt
```
Logs and checkpoints are saved to `logs/lego_default_dyadic/`.

### 4. Train Adaptive NeRF (Empirical FFT Frequencies)
Train NeRF using carrier frequencies sampled directly from the training views' empirical FFT distribution:
```bash
python train.py --config configs/custom_frequency.txt
```
Logs and checkpoints are saved to `logs/lego_adaptive_fft/`.

### 5. Custom Command-Line Overrides
You can override any parameter directly from the command line:
```bash
python train.py \
    --datadir data/tiny_lego \
    --expname lego_experiment_1 \
    --encoding_type empirical \
    --num_freqs 12 \
    --netdepth 8 \
    --netwidth 256 \
    --batch_size 1024 \
    --n_iters 2000 \
    --i_print 100 \
    --i_weights 500
```

### 6. Evaluate Novel Views & Quantitative Metrics
Evaluate a trained model checkpoint on the test split:
```bash
python evaluate.py \
    --checkpoint logs/lego_default_dyadic/checkpoint.tar \
    --output_dir logs/eval_default \
    --split test
```
This script renders the novel views, saves rendered PNGs and target comparisons to `logs/eval_default/`, and writes a `metrics.json` file containing Mean **PSNR** and Mean **SSIM**.

---

## 6. Pushing to GitHub

To push this repository to GitHub, use the included helper script:

```bash
./push_to_github.sh [REPO_NAME] [VISIBILITY]
```

- `REPO_NAME`: Name of the GitHub repository (default: `nerf-frequency-encoding`).
- `VISIBILITY`: `private` (default) or `public`.

### Example
```bash
# Push as a private repository
./push_to_github.sh nerf-frequency-encoding private

# Push as a public repository
./push_to_github.sh nerf-frequency-encoding public
```

If you are not yet authenticated with GitHub CLI, run:
```bash
gh auth login -h github.com
```
and then rerun `./push_to_github.sh`.

---

## 7. Configuration Reference

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--config` | `str` | `None` | Path to `.txt` configuration file |
| `--expname` | `str` | `lego_default_dyadic` | Experiment name (used for logging directory) |
| `--basedir` | `str` | `./logs` | Root directory for experiment checkpoints |
| `--datadir` | `str` | `./data/tiny_lego` | Dataset path containing `transforms_*.json` |
| `--encoding_type` | `str` | `dyadic` | Frequency selection: `dyadic` or `empirical` / `fft_empirical` |
| `--num_freqs` | `int` | `10` | Number of frequency bands for spatial coordinates $\mathbf{x}$ |
| `--num_freqs_views` | `int` | `4` | Number of frequency bands for view directions $\mathbf{d}$ |
| `--netdepth` | `int` | `8` | Number of layers in coordinate MLP |
| `--netwidth` | `int` | `256` | Hidden dimension of coordinate MLP |
| `--batch_size` | `int` | `1024` | Number of ray samples per optimization step |
| `--n_samples` | `int` | `64` | Coarse stratified depth samples per ray |
| `--n_importance` | `int` | `0` | Fine hierarchical depth samples per ray |
| `--lrate` | `float` | `5e-4` | Initial Adam learning rate |
| `--n_iters` | `int` | `1000` | Total training optimization steps |
| `--white_bkgd` | `flag` | `False` | Render synthetic data on white background |
| `--half_res` | `flag` | `False` | Downsample input images by 2x |
