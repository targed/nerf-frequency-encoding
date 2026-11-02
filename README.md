# Optimizing NeRF Image Encoding from Image Frequency Content

This repository implements the research project for CS 5404: "Optimizing Neural Radiance Field Image Encoding from Image Frequency Content".

## Project Overview

NeRF traditionally maps low-dimensional spatial coordinates to high-dimensional spaces using a fixed dyadic geometric series $2^0, 2^1, \dots, 2^{L-1}$. This project tests an adaptive encoding framework where frequency carriers are sampled directly from the empirical Fourier magnitude distribution of the training views.

## Quickstart

### 1. Environment Setup
```bash
./setup_env.sh
source .venv-nerf/bin/activate
```

### 2. Run Tests
```bash
pytest tests/ -v
```

### 3. Compute Image Frequency Carriers
```bash
python -m src.frequency_analysis --data_dir data/tiny_lego
```

### 4. Train NeRF
- Baseline dyadic encoding:
  ```bash
  python train.py --config configs/default.txt
  ```
- Frequency-adaptive encoding:
  ```bash
  python train.py --config configs/custom_frequency.txt
  ```

### 5. Evaluate Novel Views
```bash
python evaluate.py --checkpoint logs/default/checkpoint.tar
```
