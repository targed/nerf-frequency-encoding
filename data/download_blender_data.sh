#!/usr/bin/env bash
set -euo pipefail

mkdir -p data
cd data

if [ ! -d "nerf_synthetic" ]; then
    echo "Downloading full NeRF synthetic dataset..."
    curl -L -O https://people.eecs.berkeley.edu/~bmild/nerf/nerf_synthetic.zip
    unzip -q nerf_synthetic.zip
    rm nerf_synthetic.zip
    echo "Downloaded nerf_synthetic dataset."
else
    echo "nerf_synthetic directory already exists."
fi
