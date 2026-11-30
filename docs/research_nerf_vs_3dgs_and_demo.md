# Research Notes: Original NeRF (`bmild/nerf`) Demo Setup & Literature Comparison (NeRF vs. 3D Gaussian Splatting)

## 1. Original NeRF Repository (`bmild/nerf`) & Demo Setup

The official implementation of *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis* (Mildenhall et al., ECCV 2020) is hosted at [`https://github.com/bmild/nerf`](https://github.com/bmild/nerf).

### 1.1 Repository Structure & Dependency Specification
* **No `requirements.txt`; uses `environment.yml`**: Unlike later PyTorch ports (e.g., `yenchenlin/nerf-pytorch`), `bmild/nerf` does **not** ship a `requirements.txt` file; instead, dependencies are pinned in [`environment.yml`](https://github.com/bmild/nerf/blob/master/environment.yml):
  * `python=3.7`
  * `cudatoolkit=10.0`
  * `tensorflow-gpu==1.15`
  * `numpy`, `matplotlib`, `imageio`, `imageio-ffmpeg`, `configargparse`, `imagemagick` (required by the LLFF data loader)
* **Example Data & Pre-trained Weights (`download_example_data.sh`)**: Running `bash download_example_data.sh` ([`download_example_data.sh`](https://github.com/bmild/nerf/blob/master/download_example_data.sh)) downloads and unpacks `nerf_example_data.zip`, providing sample datasets such as the synthetic Blender `lego` scene and the real forward-facing LLFF `fern` scene (along with example configs under `configs/lego.txt` and `configs/fern.txt` and log/checkpoint directories such as `logs/lego_test/` and `logs/fern_test/`).
* **Full Training & Rendering (`run_nerf.py`)**: [`run_nerf.py`](https://github.com/bmild/nerf/blob/master/run_nerf.py) implements the full coarse-to-fine NeRF pipeline (positional encoding, 8-layer MLP, hierarchical volume sampling, and ray batching):
  * Train from scratch: `python run_nerf.py --config configs/lego.txt`
  * Render-only evaluation from a checkpoint: `python run_nerf.py --config configs/lego.txt --render_only` (skips the optimization loop and renders novel-view images/spiral videos from saved weights).
* **Lightweight Demo (`tiny_nerf.ipynb`)**: [`tiny_nerf.ipynb`](https://github.com/bmild/nerf/blob/master/tiny_nerf.ipynb) is a self-contained Colab notebook that strips out hierarchical sampling and view-direction conditioning. It downloads [`tiny_nerf_data.npz`](https://people.eecs.berkeley.edu/~bmild/nerf/tiny_nerf_data.npz) (106 synthetic Lego images at `100x100` resolution, `4x4` camera-to-world poses, and focal length) and trains quickly on a basic GPU or CPU.

### 1.2 Modern Python / CUDA / CPU Compatibility Constraints
* **Python & TensorFlow 1.15**: Official `tensorflow==1.15` / `tensorflow-gpu==1.15` PyPI/Conda wheels only support Python `<= 3.7` and cannot be installed natively on modern Python (`3.8+`–`3.12+`).
* **CUDA 10.0 vs. Modern GPUs**: `cudatoolkit=10.0` targets older NVIDIA architectures (e.g., Pascal/Volta/Turing) and is incompatible with modern Ampere/Ada/Hopper/Blackwell GPUs (`sm_80+`), which require CUDA 11+.
* **`tiny_nerf.ipynb` Compatibility**: The notebook explicitly relies on TF 1.x compatibility shims (`%tensorflow_version 1.x` and `tf.compat.v1.enable_eager_execution()`) ([`tiny_nerf.ipynb`](https://github.com/bmild/nerf/blob/master/tiny_nerf.ipynb)).
* **Practical Options Today**:
  1. **Original `bmild/nerf` (`run_nerf.py`)**: Requires either a legacy Conda environment (`python=3.7`, CPU-only `tensorflow==1.15` for slow inference/testing) or an NVIDIA NGC TensorFlow 1.15 container with backward-compatible CUDA support.
  2. **Modern PyTorch / TF 2.x**: For modern Python (`3.10+`) and CUDA 11/12 GPUs, a clean PyTorch re-implementation (such as `yenchenlin/nerf-pytorch` or this project's `src/` pipeline) or running `tiny_nerf.ipynb` under `tf.compat.v1` / Keras is required.

---

## 2. Literature Review: NeRF (ECCV 2020) vs. 3D Gaussian Splatting (SIGGRAPH 2023)

Primary sources:
* **NeRF**: Mildenhall et al., *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV 2020 ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934); [`bmild/nerf`](https://github.com/bmild/nerf)).
* **3DGS**: Kerbl et al., *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*, ACM TOG / SIGGRAPH 2023 ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079); [`graphdeco-inria/gaussian-splatting`](https://github.com/graphdeco-inria/gaussian-splatting)).

### 2.1 Architectural & Algorithmic Comparison

| Dimension | NeRF (Mildenhall et al., 2020) | 3D Gaussian Splatting (Kerbl et al., 2023) |
| :--- | :--- | :--- |
| **Scene Representation** | **Continuous implicit 5D function** $F_\Theta: (\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma)$ parameterized by an MLP: 8 fully-connected ReLU layers (width 256, skip connection at layer 5) predicting $\sigma$ and a 256-dim feature, followed by a 1-layer (width 128) head conditioned on $\mathbf{d}$ predicting RGB ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934), Sec. 3 & Appendix A). | **Explicit unstructured 3D primitives**: anisotropic 3D Gaussians initialized from SfM (COLMAP) sparse points, each storing 3D position $\boldsymbol{\mu}$, 3D covariance $\Sigma = R S S^T R^T$ (rotation quaternion + 3D scale), opacity $\alpha$, and **Spherical Harmonics (SH)** coefficients for view-dependent RGB ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079), Sec. 4). |
| **Rendering Pipeline** | **Stochastic ray marching + hierarchical volume quadrature**: evaluates $N_c = 64$ stratified samples with a coarse MLP, builds a piecewise-constant PDF along each ray, and evaluates $N_f = 128$ importance-sampled points with a fine MLP (192 MLP queries/pixel/ray) ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934), Sec. 4 & 5.2). | **Differentiable tile-based rasterization**: projects 3D Gaussians to 2D splats ($\Sigma' = J W \Sigma W^T J^T$), splits the screen into **16x16 pixel tiles**, radix-sorts splats by tile ID + depth, and performs exact front-to-back $\alpha$-blending per pixel without ray marching ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079), Sec. 6). |
| **High-Frequency Detail Handling** | **Sinusoidal Positional Encoding** $\gamma(p) = (\sin(2^0\pi p), \cos(2^0\pi p), \dots, \sin(2^{L-1}\pi p), \cos(2^{L-1}\pi p))$ with $L=10$ for $\mathbf{x}$ and $L=4$ for $\mathbf{d}$ to overcome MLP spectral bias toward low-frequency functions ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934), Sec. 5.1). | **Adaptive Density Control + Anisotropic Covariance**: periodically (e.g., every 100 iters, with opacity resets every 3,000 iters) **clones** small Gaussians in under-reconstructed regions, **splits** large Gaussians in over-reconstructed high-variance regions, and prunes near-transparent/oversized Gaussians ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079), Sec. 5.2). |
| **Training Time** | **~1–2 days** per scene on a single NVIDIA V100 GPU (100k–300k iterations) ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934), Sec. 5.2). | **~6 min** (`7k` iterations) to **~41m33s** (`30k` iterations, Mip-NeRF360 average on NVIDIA RTX A6000) ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079), Table 1). |
| **Rendering Speed (FPS)** | **~0.03 FPS** (~30 seconds per `800x800` frame on V100) ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934), Sec. 5.2). | **Real-time: ~134 FPS** at `1080p` on Mip-NeRF360 (`30k` model) ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079), Table 1). |
| **Memory / Storage Footprint** | **~5 MB** for MLP weights ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934), Sec. 1), with minimal runtime VRAM for inference, at the cost of massive compute per ray. | **~734 MB** average `.ply` storage on Mip-NeRF360 (`30k` model) ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079), Table 1); official repo recommends **24 GB VRAM** GPUs for full-resolution training ([`graphdeco-inria/gaussian-splatting`](https://github.com/graphdeco-inria/gaussian-splatting)). |

### 2.2 Quantitative Fidelity (Primary Paper Benchmarks)

* **NeRF (`arXiv:2003.08934`, Table 1)**:
  * **Synthetic NeRF (Blender, 8 scenes)**: `31.01` dB PSNR, `0.947` SSIM, `0.081` LPIPS.
  * **Real Forward-Facing (LLFF, 8 scenes)**: `26.50` dB PSNR, `0.811` SSIM, `0.250` LPIPS.
* **3D Gaussian Splatting (`arXiv:2308.04079`, Table 1 & Synthetic evaluations)**:
  * **Mip-NeRF360 (`Ours-30K`)**: `27.21` dB PSNR, `0.815` SSIM, `0.214` LPIPS (`41m33s` train, `134` FPS, `734` MB).
  * **Tanks & Temples (`Ours-30K`)**: `23.14` dB PSNR, `0.841` SSIM, `0.183` LPIPS.
  * **Deep Blending (`Ours-30K`)**: `29.41` dB PSNR, `0.903` SSIM, `0.243` LPIPS.
  * **Synthetic NeRF (Blender)**: `33.32` dB PSNR.

### 2.3 Failure Modes, Trade-offs & Role of Frequency-Aware Positional Encoding
* **NeRF Failure Modes**: Without positional encoding $\gamma(p)$, standard ReLU MLPs exhibit strong **spectral bias** toward low frequencies, producing oversmoothed geometry and blurry textures ([arXiv:2003.08934](https://arxiv.org/abs/2003.08934), Sec. 5.1 & 6.3). Conversely, overly high $L$ without multi-scale filtering causes aliasing at varying camera distances. Querying an MLP hundreds of times per ray makes both training and rendering compute-bound.
* **3DGS Failure Modes**: Explicit primitives can produce **elongated/"splotchy" Gaussians** in poorly constrained regions and **"popping" artifacts** when depth-sorting order or adaptive density control (splitting/cloning) abruptly changes primitive visibility across viewpoints ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079), Sec. 8). It also trades NeRF's ~5 MB compact implicit weights for hundreds of megabytes of explicit point/covariance/SH storage and depends on SfM (COLMAP) initialization.
* **Evolution from Positional Encoding to Explicit Primitives**: NeRF demonstrated that overcoming neural spectral bias via **frequency-aware positional encoding** $\gamma(p)$ unlocks photorealistic 3D reconstruction, but at the cost of evaluating a global coordinate MLP along every ray. 3DGS bypasses coordinate-MLP spectral bias entirely by replacing the implicit frequency-encoded field with **spatially localized, anisotropic 3D Gaussians** whose scale and density adapt directly to local geometric/textural frequency—trading compact implicit representation for real-time GPU rasterization.
