"""Evaluation pipeline for Neural Radiance Fields (NeRF).

Loads trained checkpoints, renders novel test views, and computes PSNR and SSIM metrics.
"""

import argparse
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoding import PositionalEncoder
from src.load_blender import load_blender_data
from src.model import NeRF
from src.rendering import get_rays, render_rays
from train import get_device


def compute_ssim(
    img1: Union[torch.Tensor, np.ndarray],
    img2: Union[torch.Tensor, np.ndarray],
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Computes Mean Structural Similarity Index (SSIM) between two images.

    Args:
        img1: First image of shape (H, W, C) or (B, C, H, W) with values in [0, 1].
        img2: Second image of shape matching img1 with values in [0, 1].
        window_size: Gaussian kernel window size.
        sigma: Standard deviation for Gaussian kernel.

    Returns:
        Mean SSIM score across channels.
    """
    t1 = torch.as_tensor(img1, dtype=torch.float32)
    t2 = torch.as_tensor(img2, dtype=torch.float32)

    if t1.ndim == 3:
        t1 = t1.permute(2, 0, 1).unsqueeze(0)
        t2 = t2.permute(2, 0, 1).unsqueeze(0)
    elif t1.ndim == 4 and t1.shape[-1] in (1, 3, 4):
        t1 = t1.permute(0, 3, 1, 2)
        t2 = t2.permute(0, 3, 1, 2)

    channels = t1.shape[1]

    # Generate 1D Gaussian kernel
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()

    # Form 2D separable Gaussian window
    kernel_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    window = kernel_2d.expand(channels, 1, window_size, window_size).to(
        device=t1.device, dtype=t1.dtype
    )

    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    pad = window_size // 2

    mu1 = F.conv2d(t1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(t2, window, padding=pad, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(t1 * t1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(t2 * t2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(t1 * t2, window, padding=pad, groups=channels) - mu1_mu2

    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )

    return float(ssim_map.mean().item())


def compute_lpips(
    img1: Union[torch.Tensor, np.ndarray],
    img2: Union[torch.Tensor, np.ndarray],
    lpips_fn: Any = None,
) -> float:
    """Computes Learned Perceptual Image Patch Similarity (LPIPS) using AlexNet.

    Args:
        img1: First image of shape (H, W, C) in [0, 1].
        img2: Second image of shape matching img1 in [0, 1].
        lpips_fn: Optional pre-initialized lpips.LPIPS callable.

    Returns:
        Scalar LPIPS perceptual distance (lower is better).
    """
    if lpips_fn is None:
        import lpips

        lpips_fn = lpips.LPIPS(net="alex")

    dev = next(lpips_fn.parameters()).device
    t1 = torch.as_tensor(img1, dtype=torch.float32, device=dev)
    t2 = torch.as_tensor(img2, dtype=torch.float32, device=dev)

    if t1.ndim == 3:
        t1 = t1[..., :3].permute(2, 0, 1).unsqueeze(0)
        t2 = t2[..., :3].permute(2, 0, 1).unsqueeze(0)

    if t1.shape[-2] < 32 or t1.shape[-1] < 32:
        target_size = (max(32, t1.shape[-2]), max(32, t1.shape[-1]))
        t1 = F.interpolate(t1, size=target_size, mode="bilinear", align_corners=False)
        t2 = F.interpolate(t2, size=target_size, mode="bilinear", align_corners=False)

    # Scale from [0, 1] to [-1, 1] as required by lpips
    t1_norm = t1 * 2.0 - 1.0
    t2_norm = t2 * 2.0 - 1.0
    with torch.no_grad():
        val = lpips_fn(t1_norm, t2_norm)
    return float(val.mean().item())


def compute_metrics(
    img_pred: Union[torch.Tensor, np.ndarray],
    img_gt: Union[torch.Tensor, np.ndarray],
    lpips_fn: Any = None,
) -> Dict[str, float]:
    """Computes MSE, PSNR, SSIM, and optionally LPIPS between predicted and ground truth images.

    Args:
        img_pred: Predicted image in range [0, 1].
        img_gt: Ground truth image in range [0, 1].
        lpips_fn: Optional pre-initialized lpips.LPIPS callable.

    Returns:
        Dictionary containing 'mse', 'psnr', 'ssim', and optionally 'lpips'.
    """
    t_pred = torch.as_tensor(img_pred, dtype=torch.float32)
    t_gt = torch.as_tensor(img_gt, dtype=torch.float32)

    mse = float(torch.mean((t_pred - t_gt) ** 2).item())
    psnr = float(-10.0 * np.log10(max(mse, 1e-10)))
    ssim = compute_ssim(t_pred, t_gt)

    out = {
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
    }
    if lpips_fn is not None:
        out["lpips"] = compute_lpips(t_pred, t_gt, lpips_fn=lpips_fn)
    return out


def render_eval_image(
    model: nn.Module,
    c2w: Union[torch.Tensor, np.ndarray],
    H: int,
    W: int,
    focal: float,
    encoder_pts: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    encoder_views: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    model_fine: Optional[nn.Module] = None,
    chunk: int = 1024 * 32,
    n_samples: int = 64,
    n_importance: int = 0,
    near: float = 2.0,
    far: float = 6.0,
    white_bkgd: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Renders a full novel camera view in ray chunks to fit within GPU/CPU memory.

    Args:
        model: Coarse NeRF model.
        c2w: 4x4 camera-to-world transformation matrix.
        H: Image height in pixels.
        W: Image width in pixels.
        focal: Focal length in pixels.
        encoder_pts: PositionalEncoder for 3D coordinates.
        encoder_views: PositionalEncoder for viewing directions.
        model_fine: Optional fine NeRF model.
        chunk: Chunk size in rays evaluated in parallel.
        n_samples: Number of coarse samples along each ray.
        n_importance: Number of fine samples along each ray.
        near: Near clipping distance plane.
        far: Far clipping distance plane.
        white_bkgd: Whether to composite against white background.
        device: Device to place ray batches on during rendering.

    Returns:
        Dictionary containing:
            - 'rgb_map': Rendered RGB image tensor of shape (H, W, 3).
            - 'depth_map': Estimated depth map tensor of shape (H, W).
    """
    rays_o, rays_d = get_rays(H, W, focal, c2w)
    rays_o_flat = rays_o.reshape(-1, 3)
    rays_d_flat = rays_d.reshape(-1, 3)

    rgb_chunks = []
    depth_chunks = []

    with torch.no_grad():
        for i in range(0, rays_o_flat.shape[0], chunk):
            batch_ro = rays_o_flat[i : i + chunk]
            batch_rd = rays_d_flat[i : i + chunk]

            if device is not None:
                batch_ro = batch_ro.to(device)
                batch_rd = batch_rd.to(device)

            ret = render_rays(
                ray_batch=(batch_ro, batch_rd),
                network=model,
                network_fine=model_fine,
                n_samples=n_samples,
                n_importance=n_importance,
                near=near,
                far=far,
                perturb=0.0,
                raw_noise_std=0.0,
                white_bkgd=white_bkgd,
                encoder_pts=encoder_pts,
                encoder_views=encoder_views,
                chunk=chunk,
            )

            rgb_chunks.append(ret["rgb_map"].cpu())
            depth_chunks.append(ret["depth_map"].cpu())

    rgb_map = torch.cat(rgb_chunks, dim=0).reshape(H, W, 3)
    depth_map = torch.cat(depth_chunks, dim=0).reshape(H, W)

    return {
        "rgb_map": rgb_map,
        "depth_map": depth_map,
    }


def evaluate(
    checkpoint_path: str,
    datadir: Optional[str] = None,
    split: str = "test",
    half_res: Optional[bool] = None,
    testskip: int = 1,
    output_dir: Optional[str] = None,
    device_str: Optional[str] = "auto",
    chunk: int = 1024 * 32,
) -> Dict[str, Any]:
    """Loads checkpoint, runs evaluation on dataset split, and returns metrics.

    Args:
        checkpoint_path: Path to .tar checkpoint file.
        datadir: Path to dataset directory (defaults to path saved in checkpoint).
        split: Dataset split to evaluate on ('test', 'val', or 'train').
        half_res: Whether to downsample images 2x (defaults to checkpoint setting).
        testskip: Frame subsampling factor for evaluation split.
        output_dir: Optional directory to save rendered test images and metrics.json.
        device_str: Device to run evaluation on ('auto', 'cpu', 'cuda').
        chunk: Chunk size in rays for image rendering.

    Returns:
        Dictionary with 'mean_psnr', 'mean_ssim', 'num_images', and 'per_image' details.
    """
    device = get_device(device_str)
    print(f"[EVAL] Loading checkpoint from {checkpoint_path} on {device}...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    ckpt_args = ckpt.get("args", {})
    if hasattr(ckpt_args, "__dict__"):
        ckpt_args = vars(ckpt_args)

    # Resolve settings from checkpoint or explicit parameters
    target_datadir = datadir if datadir is not None else ckpt_args.get("datadir", "./data/tiny_lego")
    use_half_res = half_res if half_res is not None else ckpt_args.get("half_res", False)
    num_freqs = ckpt_args.get("num_freqs", 10)
    num_freqs_views = ckpt_args.get("num_freqs_views", 4)
    netdepth = ckpt_args.get("netdepth", 8)
    netwidth = ckpt_args.get("netwidth", 256)
    n_samples = ckpt_args.get("n_samples", 64)
    n_importance = ckpt_args.get("n_importance", 0)
    near = ckpt_args.get("near", 2.0)
    far = ckpt_args.get("far", 6.0)
    white_bkgd = ckpt_args.get("white_bkgd", False)
    freq_bands = ckpt.get("freq_bands", None)

    # Reconstruct encoders
    encoder_pts = PositionalEncoder(
        num_freqs=num_freqs,
        freq_bands=freq_bands,
        input_dim=3,
    ).to(device)

    encoder_views = PositionalEncoder(
        num_freqs=num_freqs_views,
        input_dim=3,
    ).to(device)

    # Reconstruct primary model
    model = NeRF(
        d_input=encoder_pts.out_dim,
        d_dir=encoder_views.out_dim,
        net_depth=netdepth,
        net_width=netwidth,
    ).to(device)
    model.load_state_dict(ckpt["network_state_dict"])
    model.eval()

    # Reconstruct optional fine model
    model_fine: Optional[NeRF] = None
    if "network_fine_state_dict" in ckpt:
        netdepth_fine = ckpt_args.get("netdepth_fine", 8)
        netwidth_fine = ckpt_args.get("netwidth_fine", 256)
        model_fine = NeRF(
            d_input=encoder_pts.out_dim,
            d_dir=encoder_views.out_dim,
            net_depth=netdepth_fine,
            net_width=netwidth_fine,
        ).to(device)
        model_fine.load_state_dict(ckpt["network_fine_state_dict"])
        model_fine.eval()

    # Load dataset
    print(f"[EVAL] Loading {split} split from {target_datadir} (half_res={use_half_res}, testskip={testskip})...")
    images, poses, _, hwf, i_split = load_blender_data(
        target_datadir, half_res=use_half_res, testskip=testskip
    )
    H, W, focal = hwf
    H, W = int(H), int(W)
    i_train, i_val, i_test = i_split

    if images.shape[-1] == 4:
        if white_bkgd:
            images = images[..., :3] * images[..., 3:] + (1.0 - images[..., 3:])
        else:
            images = images[..., :3] * images[..., 3:]

    images_t = torch.as_tensor(images, dtype=torch.float32)
    poses_t = torch.as_tensor(poses, dtype=torch.float32)

    eval_indices = i_test if split == "test" else (i_val if split == "val" else i_train)
    print(f"[EVAL] Evaluating {len(eval_indices)} frames...")

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    lpips_fn = None
    try:
        import lpips

        lpips_fn = lpips.LPIPS(net="alex").cpu()
        lpips_fn.eval()
    except ImportError:
        print("[EVAL] Warning: lpips package not installed; skipping LPIPS calculation.")

    metrics_per_img: List[Dict[str, Any]] = []
    psnrs: List[float] = []
    ssims: List[float] = []
    lpipss: List[float] = []

    for idx, frame_idx in enumerate(eval_indices):
        c2w = poses_t[frame_idx]
        gt_img = images_t[frame_idx]

        render_res = render_eval_image(
            model=model,
            c2w=c2w,
            H=H,
            W=W,
            focal=focal,
            encoder_pts=encoder_pts,
            encoder_views=encoder_views,
            model_fine=model_fine,
            chunk=chunk,
            n_samples=n_samples,
            n_importance=n_importance,
            near=near,
            far=far,
            white_bkgd=white_bkgd,
            device=device,
        )

        pred_rgb = render_res["rgb_map"]
        metrics = compute_metrics(pred_rgb, gt_img, lpips_fn=lpips_fn)
        metrics["frame_idx"] = int(frame_idx)
        metrics_per_img.append(metrics)
        psnrs.append(metrics["psnr"])
        ssims.append(metrics["ssim"])
        if "lpips" in metrics:
            lpipss.append(metrics["lpips"])

        lpips_msg = f" | LPIPS: {metrics['lpips']:.4f}" if "lpips" in metrics else ""
        print(
            f"Frame {idx+1}/{len(eval_indices)} (index {frame_idx}) | "
            f"PSNR: {metrics['psnr']:.2f} dB | SSIM: {metrics['ssim']:.4f}{lpips_msg}"
        )

        if output_dir is not None:
            pred_np = np.clip(pred_rgb.numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
            imageio.imwrite(os.path.join(output_dir, f"{split}_{idx:03d}_pred.png"), pred_np)

            gt_np = np.clip(gt_img.numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
            imageio.imwrite(os.path.join(output_dir, f"{split}_{idx:03d}_gt.png"), gt_np)

    mean_psnr = float(np.mean(psnrs)) if len(psnrs) > 0 else 0.0
    mean_ssim = float(np.mean(ssims)) if len(ssims) > 0 else 0.0
    mean_lpips = float(np.mean(lpipss)) if len(lpipss) > 0 else None

    summary = {
        "mean_psnr": mean_psnr,
        "mean_ssim": mean_ssim,
        "mean_lpips": mean_lpips,
        "num_images": len(eval_indices),
        "split": split,
        "checkpoint": checkpoint_path,
        "per_image": metrics_per_img,
    }

    print("========================================")
    print(f"Evaluation Results on '{split}' split ({len(eval_indices)} views):")
    print(f"Mean PSNR:  {mean_psnr:.2f} dB")
    print(f"Mean SSIM:  {mean_ssim:.4f}")
    if mean_lpips is not None:
        print(f"Mean LPIPS: {mean_lpips:.4f}")
    print("========================================")

    if output_dir is not None:
        metrics_path = os.path.join(output_dir, "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[EVAL] Metrics saved to {metrics_path}")

    return summary


def main() -> None:
    """CLI entrypoint for NeRF evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate NeRF Checkpoint on Novel Views")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .tar file")
    parser.add_argument("--datadir", type=str, default=None, help="Dataset directory override")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "train"])
    parser.add_argument("--half_res", action="store_true", help="Force half-resolution")
    parser.add_argument("--testskip", type=int, default=1, help="Subsample evaluation views")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save renders and metrics")
    parser.add_argument("--chunk", type=int, default=1024 * 32, help="Ray batch chunk size")
    parser.add_argument("--device", type=str, default="auto", help="Execution device ('auto', 'cpu', 'cuda')")

    args = parser.parse_args()
    evaluate(
        checkpoint_path=args.checkpoint,
        datadir=args.datadir,
        split=args.split,
        half_res=args.half_res if args.half_res else None,
        testskip=args.testskip,
        output_dir=args.output_dir,
        device_str=args.device,
        chunk=args.chunk,
    )


if __name__ == "__main__":
    main()
