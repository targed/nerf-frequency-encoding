# Report Sections: Literature Review (NeRF vs. 3DGS) & Running Original NeRF Code

This document provides report-ready prose, tables, and figure references for the CS 5404 final report (CVPR format).

---

## 1. Related Work / Literature Review: From NeRF to 3D Gaussian Splatting

Neural Radiance Fields (NeRF) [Mildenhall et al., 2020] established continuous implicit scene representations for novel view synthesis by parameterizing volumetric density $\sigma$ and view-dependent emitted color $\mathbf{c}$ with a coordinate-based multilayer perceptron (MLP), $F_\Theta: (\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma)$. A central obstacle in training coordinate MLPs directly on 3D positions is **spectral bias** [Rahaman et al., 2019]: standard ReLU networks converge rapidly on low-frequency global structure while failing to capture sharp high-frequency edges and textures. NeRF overcomes this by mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ through a deterministic sinusoidal positional encoding $\gamma(p) = [\sin(2^0\pi p), \cos(2^0\pi p), \dots, \sin(2^{L-1}\pi p), \cos(2^{L-1}\pi p)]$ before the MLP, using $L=10$ for position and $L=4$ for direction [Mildenhall et al., 2020; Tancik et al., 2020]. Combined with hierarchical volume quadrature (64 coarse + 128 fine samples per ray), NeRF achieves `31.01` dB PSNR on Synthetic Blender scenes and `26.50` dB on real forward-facing LLFF scenes using only ~5 MB of network weights. However, evaluating an 8-layer MLP nearly 200 times per pixel makes both training (~1–2 days on a V100) and rendering (~0.03 FPS at `800x800`) computationally expensive.

To break this volumetric ray-marching bottleneck, **3D Gaussian Splatting (3DGS)** [Kerbl et al., 2023] replaces the implicit coordinate MLP with an **explicit, unstructured set of anisotropic 3D Gaussians** initialized from Structure-from-Motion (COLMAP) sparse points. Each Gaussian stores a 3D center $\boldsymbol{\mu}$, an anisotropic 3D covariance $\Sigma = R S S^T R^T$ (parameterized by a rotation quaternion and 3D scale), an opacity $\alpha$, and Spherical Harmonics (SH) coefficients for view-dependent appearance. Rather than marching rays through an MLP, 3DGS projects 3D Gaussians onto the image plane ($\Sigma' = J W \Sigma W^T J^T$), partitions the screen into `16x16` tiles, radix-sorts splats by tile ID and depth, and performs exact front-to-back $\alpha$-blending in a differentiable CUDA rasterizer. High-frequency detail is recovered not via global Fourier positional encodings, but through **adaptive density control**: periodically cloning small Gaussians in under-reconstructed regions, splitting large Gaussians in high-variance regions, and pruning near-transparent primitives.

| Dimension | NeRF (Mildenhall et al., ECCV 2020) | 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) |
| :--- | :--- | :--- |
| **Scene Representation** | Continuous implicit 5D MLP ($F_\Theta: (\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma)$) | Explicit anisotropic 3D Gaussians ($\boldsymbol{\mu}, \Sigma, \alpha$) + Spherical Harmonics |
| **Rendering Pipeline** | Stochastic ray marching + hierarchical quadrature (64 + 128 samples/ray) | Differentiable `16x16` tile-based rasterization + radix depth sort + $\alpha$-blending |
| **High-Frequency Mechanism** | Sinusoidal positional encoding $\gamma(p)$ ($L=10$ pos, $L=4$ dir) | Adaptive density control (clone/split/prune) + anisotropic 3D covariance |
| **Training Time** | ~1–2 days per scene (NVIDIA V100) | ~6 min (`7k` iters) to ~41m33s (`30k` iters, Mip-NeRF360 avg, RTX A6000) |
| **Rendering Speed** | ~0.03 FPS (`800x800` on V100) | ~134 FPS (`1080p` on Mip-NeRF360 `30k`) |
| **Storage / Memory** | ~5 MB MLP weights | ~734 MB `.ply` point cloud (Mip-NeRF360 avg); ~24 GB VRAM recommended for training |
| **Benchmark Quality** | `31.01` dB PSNR (Synthetic Blender); `26.50` dB (LLFF) | `33.32` dB PSNR (Synthetic Blender); `27.21` dB (Mip-NeRF360) |
| **Primary Trade-offs** | Compact weights, slow ray marching, fixed dyadic frequency grid | Real-time rendering, large storage, SfM dependency, potential "popping"/splotch artifacts |

**Relevance to Our Work:** This progression highlights a fundamental trade-off between **implicit frequency-encoded fields** (compact ~5 MB storage, no SfM point-cloud requirement, but compute-bound by MLP spectral capacity) and **explicit spatial primitives** (real-time rasterization, but hundreds of megabytes of memory). Our project investigates the implicit paradigm directly: rather than discarding NeRF's compact MLP representation, we target its fixed dyadic frequency grid ($\omega_k = 2^k$), replacing static octaves with empirical carrier frequencies sampled from the 2D FFT power spectral density of the training views.

---

## 2. NeRF Neural Network Architecture

*(See figure: `docs/figures/nerf_mlp_architecture.png`)*

Following Mildenhall et al. (2020) and implemented in `src/model.py`, the NeRF MLP separates geometric density prediction from view-dependent radiance:
- **Coordinate Backbone**: Encoded 3D coordinates $\gamma(\mathbf{x}) \in \mathbb{R}^{63}$ (for $L=10$, or $3 + 6N$ for $N$ empirical FFT carriers) pass through an 8-layer ReLU MLP of width `256`, with a skip connection concatenating $\gamma(\mathbf{x})$ after layer 4 (`[256, 63] = 319` inputs to layer 5).
- **View-Independent Density**: A linear head `FC(256 -> 1)` predicts raw volume density $\sigma$, enforcing multiview geometric consistency.
- **View-Dependent Color**: A `256`-dim feature vector is concatenated with the encoded viewing direction $\gamma(\mathbf{d}) \in \mathbb{R}^{27}$ ($L=4$), passed through one `FC(283 -> 128) + ReLU` layer, and mapped via `FC(128 -> 3) + Sigmoid` to RGB color $\mathbf{c} \in [0, 1]^3$.

---

## 3. Running the Original NeRF Implementation (`bmild/nerf`)

*(See figure: `docs/figures/original_nerf_demo_output.png`)*

To establish a ground-truth reference and verify the canonical pipeline, we cloned and executed the official NeRF repository (`https://github.com/bmild/nerf`, Mildenhall et al., 2020) using its pre-trained `lego_example` checkpoint (`model_200000.npy` and `model_fine_200000.npy`, downloaded via `download_example_weights.sh`) and the `tiny_nerf_data.npz` holdout pose (`poses[101]`).

### Environment & Compatibility Findings
- **Legacy Dependency Stack**: The original `bmild/nerf` `environment.yml` pins `python=3.7`, `tensorflow-gpu==1.15`, and `cudatoolkit=10.0`.
- **Modern Hardware Constraint**: `tensorflow==1.15` wheels are unavailable for Python 3.8+, and `cudatoolkit=10.0` does not support modern Blackwell/Ada/Ampere GPUs (specifically, our local workstation's NVIDIA GeForce RTX 5070 Ti with CUDA capability `sm_120`).
- **Reproducible Execution via Container**: To run the unmodified `run_nerf.py` TensorFlow 1.15 code cleanly without polluting the host system, we executed it inside the official `tensorflow/tensorflow:1.15.5-py3` Docker container on CPU (`AVX2`/`FMA`).

### Demo Execution & Observations
- **Command Run**: Loaded `logs/lego_example/config.txt` and restored step `200001` via `run_nerf.create_nerf(args)`, then invoked `run_nerf.render(...)` with `near=2.0`, `far=6.0`, `N_samples=64`, and `N_importance=64`.
- **Measured Runtime (CPU)**:
  - `100x100` holdout render: **7.85 s** (16.03 dB PSNR against the black-background `tiny_nerf_data.npz` reference; note that `lego_example` was trained with `white_bkgd=True`, leaving slight white-alpha background halos when evaluated with `white_bkgd=False`).
  - `200x200` holdout render: **26.96 s**.
- **Qualitative Result**: As shown in `docs/figures/original_nerf_demo_output.png`, the restored 200k-step coarse-to-fine NeRF model synthesizes sharp Lego stud geometry and a coherent disparity map from the unseen holdout pose, directly illustrating both the visual fidelity of hierarchical volume rendering and the high per-frame inference cost that motivates our modern PyTorch re-implementation and frequency-encoding optimization.

