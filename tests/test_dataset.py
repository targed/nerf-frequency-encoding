"""Tests for synthetic dataset loader and pose generation."""

import os
import pytest
import numpy as np
from src.load_blender import load_blender_data, pose_spherical


def test_load_blender_data():
    """Verify loading tiny blender dataset with half_res=True."""
    data_dir = "data/tiny_lego"
    images, poses, render_poses, hwf, i_split = load_blender_data(data_dir, half_res=True)
    assert images.ndim == 4
    assert images.shape[-1] == 4 or images.shape[-1] == 3
    assert poses.ndim == 3
    assert poses.shape[1:] == (4, 4)
    H, W, focal = hwf
    assert H > 0 and W > 0 and focal > 0
    assert len(i_split) == 3  # i_train, i_val, i_test


def test_load_blender_data_full_res():
    """Verify loading tiny blender dataset with full resolution."""
    data_dir = "data/tiny_lego"
    images, poses, render_poses, hwf, i_split = load_blender_data(data_dir, half_res=False)
    H, W, focal = hwf
    assert H == 32 and W == 32
    assert focal > 0
    assert images.shape[1:3] == (32, 32)
    # Check that half_res halves dimensions and focal length
    images_half, _, _, hwf_half, _ = load_blender_data(data_dir, half_res=True)
    H_half, W_half, focal_half = hwf_half
    assert H_half == 16 and W_half == 16
    assert np.isclose(focal_half, focal / 2.0)
    assert images_half.shape[1:3] == (16, 16)


def test_load_blender_data_testskip():
    """Verify testskip parameter subsamples test split."""
    data_dir = "data/tiny_lego"
    images, poses, _, _, i_split = load_blender_data(data_dir, testskip=2)
    i_train, i_val, i_test = i_split
    assert len(i_train) == 4
    assert len(i_val) == 4
    assert len(i_test) == 2


def test_pose_spherical():
    """Verify pose_spherical produces valid 4x4 camera-to-world transform."""
    c2w = pose_spherical(theta=0.0, phi=0.0, radius=4.0)
    assert c2w.shape == (4, 4)
    assert np.allclose(c2w[3, :], [0, 0, 0, 1])
    # Rotation part (upper-left 3x3) should be orthogonal: R @ R.T == I
    R = c2w[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)
    # Determinant of rotation matrix is +1
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-5)


def test_render_poses_generation():
    """Verify render_poses generated have 40 spiral/orbit views."""
    data_dir = "data/tiny_lego"
    _, _, render_poses, _, _ = load_blender_data(data_dir)
    assert render_poses.shape == (40, 4, 4)
    for pose in render_poses:
        assert np.allclose(pose[3, :], [0, 0, 0, 1])
        R = pose[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)


def test_load_blender_data_fallback(tmp_path):
    """Verify fallback to transforms_train.json when val/test JSONs are absent."""
    import json
    import imageio.v2 as imageio

    dummy_img = np.ones((16, 16, 4), dtype=np.uint8) * 128
    imageio.imwrite(tmp_path / "img.png", dummy_img)
    meta = {
        "camera_angle_x": 0.5,
        "frames": [{"file_path": "./img", "transform_matrix": np.eye(4).tolist()}],
    }
    with open(tmp_path / "transforms_train.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    images, poses, render_poses, hwf, i_split = load_blender_data(str(tmp_path))
    assert len(images) == 3  # 1 per split (train, val, test)
    assert len(i_split) == 3
    assert hwf[0] == 16 and hwf[1] == 16

