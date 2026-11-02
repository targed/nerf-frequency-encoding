"""Blender synthetic dataset loader and camera pose utilities for NeRF."""

import json
import os
from typing import List, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


def trans_t(t: float) -> np.ndarray:
    """Generate 4x4 translation matrix along the z-axis."""
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, float(t)],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)


def rot_phi(phi: float) -> np.ndarray:
    """Generate 4x4 rotation matrix around the x-axis."""
    cos_p = np.cos(phi)
    sin_p = np.sin(phi)
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cos_p, -sin_p, 0.0],
        [0.0, sin_p, cos_p, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)


def rot_theta(th: float) -> np.ndarray:
    """Generate 4x4 rotation matrix around the y-axis."""
    cos_t = np.cos(th)
    sin_t = np.sin(th)
    return np.array([
        [cos_t, 0.0, -sin_t, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [sin_t, 0.0, cos_t, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)


def pose_spherical(theta: float, phi: float, radius: float) -> np.ndarray:
    """Compute 4x4 camera-to-world pose matrix for spherical camera path."""
    c2w = trans_t(radius)
    c2w = rot_phi(phi / 180.0 * np.pi) @ c2w
    c2w = rot_theta(theta / 180.0 * np.pi) @ c2w
    # Coordinate frame convention transformation for Blender
    c2w = np.array([
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32) @ c2w
    return c2w.astype(np.float32)


def load_blender_data(
    basedir: str,
    half_res: bool = False,
    testskip: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, float], List[np.ndarray]]:
    """Load NeRF synthetic Blender dataset.

    Args:
        basedir: Root directory containing transforms_*.json and image files.
        half_res: Whether to downsample images and focal length by 2x.
        testskip: Subsampling factor for the test split frames.

    Returns:
        imgs: Float32 array of shape (N, H, W, C) scaled to [0, 1].
        poses: Float32 array of shape (N, 4, 4) camera-to-world matrices.
        render_poses: Float32 array of shape (40, 4, 4) spiral render poses.
        hwf: Tuple containing (H, W, focal_length).
        i_split: List of 3 index arrays for [train, val, test] splits.
    """
    splits = ["train", "val", "test"]
    metas = {}
    for s in splits:
        meta_path = os.path.join(basedir, f"transforms_{s}.json")
        if not os.path.exists(meta_path):
            # Fall back to transforms_train.json if val/test split files are absent
            meta_path = os.path.join(basedir, "transforms_train.json")
        with open(meta_path, "r", encoding="utf-8") as fp:
            metas[s] = json.load(fp)

    all_imgs = []
    all_poses = []
    counts = [0]
    for s in splits:
        meta = metas[s]
        imgs = []
        poses = []
        skip = testskip if (s == "test" and testskip > 0) else 1

        for frame in meta["frames"][::skip]:
            f_path = frame["file_path"]
            if not f_path.endswith(".png"):
                fname = os.path.join(basedir, f_path + ".png")
            else:
                fname = os.path.join(basedir, f_path)

            if not os.path.exists(fname):
                base_name = os.path.basename(f_path)
                if not base_name.endswith(".png"):
                    base_name = base_name + ".png"
                fname = os.path.join(basedir, base_name)

            img = imageio.imread(fname)
            imgs.append(img)
            poses.append(np.array(frame["transform_matrix"], dtype=np.float32))

        imgs = (np.array(imgs) / 255.0).astype(np.float32)
        poses = np.array(poses).astype(np.float32)
        counts.append(counts[-1] + imgs.shape[0])
        all_imgs.append(imgs)
        all_poses.append(poses)

    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(3)]
    imgs = np.concatenate(all_imgs, 0)
    poses = np.concatenate(all_poses, 0)

    H, W = int(imgs[0].shape[0]), int(imgs[0].shape[1])
    camera_angle_x = float(metas["train"]["camera_angle_x"])
    focal = 0.5 * float(W) / np.tan(0.5 * camera_angle_x)

    if half_res:
        H = H // 2
        W = W // 2
        focal = focal / 2.0

        imgs_half_res = np.zeros((imgs.shape[0], H, W, imgs.shape[-1]), dtype=np.float32)
        for i, img in enumerate(imgs):
            if _HAS_CV2:
                imgs_half_res[i] = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            else:
                im = Image.fromarray(np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8))
                im = im.resize((W, H), Image.Resampling.BILINEAR)
                imgs_half_res[i] = np.array(im).astype(np.float32) / 255.0
        imgs = imgs_half_res

    render_poses = np.stack(
        [pose_spherical(angle, -30.0, 4.0) for angle in np.linspace(-180.0, 180.0, 40 + 1)[:-1]],
        0,
    )

    return imgs, poses, render_poses, (H, W, focal), i_split
