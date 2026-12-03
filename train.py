"""Training pipeline for Neural Radiance Fields (NeRF).

Supports standard dyadic positional encoding and empirical Fourier frequency sampling.
"""

import json
import os
import random
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union

import configargparse
import numpy as np
import torch
import torch.nn as nn

from src.encoding import PositionalEncoder
from src.frequency_analysis import compute_scene_frequencies
from src.load_blender import load_blender_data
from src.model import NeRF
from src.rendering import get_rays, render_rays


def get_device(device_str: Optional[str] = "auto") -> torch.device:
    """Safely select execution device.

    Verifies CUDA compute capability to prevent runtime SM incompatibility errors,
    falling back to CPU if necessary.

    Args:
        device_str: Target device string ('auto', 'cpu', 'cuda', etc.).

    Returns:
        torch.device to be used for computation.
    """
    if device_str is not None and device_str != "auto":
        return torch.device(device_str)

    if torch.cuda.is_available():
        try:
            # Probe device with a lightweight tensor operation to detect SM mismatches
            probe = torch.zeros(1, device="cuda")
            _ = probe + 1.0
            return torch.device("cuda")
        except RuntimeError:
            return torch.device("cpu")

    return torch.device("cpu")


def build_arg_parser() -> configargparse.ArgumentParser:
    """Builds argument parser supporting config file loading and CLI flags.

    Returns:
        ConfigArgParse ArgumentParser instance.
    """
    parser = configargparse.ArgumentParser(
        description="NeRF Training with Custom Frequency Encodings"
    )
    parser.add_argument(
        "--config", is_config_file=True, help="Path to config file"
    )
    parser.add_argument(
        "--expname", type=str, default="lego_default_dyadic", help="Experiment name"
    )
    parser.add_argument(
        "--basedir", type=str, default="./logs", help="Base directory for logs and checkpoints"
    )
    parser.add_argument(
        "--datadir", type=str, default="./data/tiny_lego", help="Dataset directory"
    )

    # Model architecture options
    parser.add_argument(
        "--netdepth", type=int, default=8, help="Depth of coordinate MLP backbone"
    )
    parser.add_argument(
        "--netwidth", type=int, default=256, help="Width of coordinate MLP backbone"
    )
    parser.add_argument(
        "--netdepth_fine", type=int, default=8, help="Depth of fine network backbone"
    )
    parser.add_argument(
        "--netwidth_fine", type=int, default=256, help="Width of fine network backbone"
    )

    # Training and optimization options
    parser.add_argument(
        "--batch_size", type=int, default=1024, help="Batch size (number of rays per step)"
    )
    parser.add_argument(
        "--lrate", type=float, default=5e-4, help="Base learning rate"
    )
    parser.add_argument(
        "--lrate_decay", type=int, default=250, help="Exponential lr decay in 1000 steps"
    )
    parser.add_argument(
        "--n_iters", type=int, default=1000, help="Total training iterations"
    )
    parser.add_argument(
        "--chunk", type=int, default=1024 * 32, help="Chunk size for rendering query points"
    )

    # Volume rendering options
    parser.add_argument(
        "--n_samples", type=int, default=64, help="Number of coarse samples per ray"
    )
    parser.add_argument(
        "--n_importance", type=int, default=0, help="Number of fine samples per ray"
    )
    parser.add_argument(
        "--near", type=float, default=2.0, help="Near clipping plane distance"
    )
    parser.add_argument(
        "--far", type=float, default=6.0, help="Far clipping plane distance"
    )
    parser.add_argument(
        "--perturb", type=float, default=1.0, help="Perturbation factor for stratified sampling"
    )
    parser.add_argument(
        "--raw_noise_std", type=float, default=0.0, help="Noise added to density predictions"
    )
    parser.add_argument(
        "--white_bkgd", action="store_true", help="Render synthetic data on white background"
    )

    # Frequency encoding options
    parser.add_argument(
        "--encoding_type",
        type=str,
        default="dyadic",
        choices=["dyadic", "empirical", "fft_empirical", "fft_unscaled"],
        help="Frequency encoding mode ('dyadic', 'empirical'/'fft_empirical', or 'fft_unscaled')",
    )
    parser.add_argument(
        "--num_freqs", type=int, default=10, help="Number of frequency bands for 3D coordinates"
    )
    parser.add_argument(
        "--num_freqs_views", type=int, default=4, help="Number of frequency bands for view directions"
    )

    # Dataset options
    parser.add_argument(
        "--half_res", action="store_true", help="Downsample images by 2x"
    )
    parser.add_argument(
        "--testskip", type=int, default=8, help="Subsampling factor for test split"
    )

    # Runtime and logging
    parser.add_argument(
        "--i_print", type=int, default=100, help="Printout frequency in iterations"
    )
    parser.add_argument(
        "--i_img", type=int, default=500, help="Image logging frequency"
    )
    parser.add_argument(
        "--i_weights", type=int, default=1000, help="Checkpoint saving frequency"
    )
    parser.add_argument(
        "--i_val", type=int, default=500, help="Validation PSNR evaluation frequency"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda')"
    )
    parser.add_argument(
        "--no_reload", action="store_true", help="Do not resume from existing checkpoint"
    )

    return parser


def run_training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    target_rgb: torch.Tensor,
    encoder_pts: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    encoder_views: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    model_fine: Optional[nn.Module] = None,
    n_samples: int = 64,
    n_importance: int = 0,
    near: float = 2.0,
    far: float = 6.0,
    perturb: float = 1.0,
    raw_noise_std: float = 0.0,
    white_bkgd: bool = False,
    chunk: int = 1024 * 32,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Executes a single forward pass, computes loss, updates parameters, and returns PSNR.

    Args:
        model: Coarse NeRF model.
        optimizer: PyTorch optimizer for model parameters.
        rays_o: Ray origins of shape (N, 3).
        rays_d: Ray directions of shape (N, 3).
        target_rgb: Ground-truth RGB target colors of shape (N, 3).
        encoder_pts: PositionalEncoder for 3D coordinates.
        encoder_views: PositionalEncoder for viewing directions.
        model_fine: Optional fine NeRF model for hierarchical sampling.
        n_samples: Number of coarse samples along each ray.
        n_importance: Number of fine samples along each ray.
        near: Near depth clipping plane.
        far: Far depth clipping plane.
        perturb: Perturbation factor for stratified sampling (1.0 for training).
        raw_noise_std: Density regularization noise standard deviation.
        white_bkgd: Whether background is white (True) or black (False).
        chunk: Chunk size for evaluating coordinate MLP.
        **kwargs: Additional keyword arguments passed to render_rays.

    Returns:
        loss: Scalar MSE loss tensor.
        psnr: Scalar peak signal-to-noise ratio tensor.
    """
    optimizer.zero_grad()

    ret = render_rays(
        ray_batch=(rays_o, rays_d),
        network=model,
        network_fine=model_fine,
        n_samples=n_samples,
        n_importance=n_importance,
        near=near,
        far=far,
        perturb=perturb,
        raw_noise_std=raw_noise_std,
        white_bkgd=white_bkgd,
        encoder_pts=encoder_pts,
        encoder_views=encoder_views,
        chunk=chunk,
        **kwargs,
    )

    rgb_pred = ret["rgb_map"]
    loss = torch.mean((rgb_pred - target_rgb) ** 2)

    # Hierarchical fine loss
    if "rgb0" in ret:
        loss = loss + torch.mean((ret["rgb0"] - target_rgb) ** 2)

    loss.backward()
    optimizer.step()

    with torch.no_grad():
        mse = torch.mean((rgb_pred.detach() - target_rgb) ** 2)
        psnr = -10.0 * torch.log10(torch.clamp(mse, min=1e-10))

    return loss, psnr


def train(args: Any) -> Dict[str, Any]:
    """Runs the NeRF training loop with the specified configuration.

    Args:
        args: Parsed configuration namespace.

    Returns:
        Dictionary containing trained models, encoders, and final metrics.
    """
    seed = getattr(args, "seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = get_device(getattr(args, "device", "auto"))
    print(f"[INIT] Using execution device: {device} (seed={seed})")

    # Create experiment output directory
    exp_dir = os.path.join(args.basedir, args.expname)
    os.makedirs(exp_dir, exist_ok=True)

    # Load Blender dataset
    print(f"[DATA] Loading dataset from {args.datadir} (half_res={args.half_res})...")
    images, poses, render_poses, hwf, i_split = load_blender_data(
        args.datadir, half_res=args.half_res, testskip=args.testskip
    )
    H, W, focal = hwf
    H, W = int(H), int(W)
    i_train, i_val, i_test = i_split
    print(f"[DATA] Loaded {len(images)} images ({H}x{W}, focal={focal:.2f}). Split: train={len(i_train)}, val={len(i_val)}, test={len(i_test)}")

    # Composite alpha channel for synthetic Blender images
    if images.shape[-1] == 4:
        if args.white_bkgd:
            images = images[..., :3] * images[..., 3:] + (1.0 - images[..., 3:])
        else:
            images = images[..., :3] * images[..., 3:]

    images_t = torch.as_tensor(images, dtype=torch.float32)
    poses_t = torch.as_tensor(poses, dtype=torch.float32)

    # Compute or select frequency carriers
    if args.encoding_type in ("empirical", "fft_empirical"):
        freq_method = "fft_empirical"
    elif args.encoding_type == "fft_unscaled":
        freq_method = "fft_unscaled"
    else:
        freq_method = "dyadic"
    print(f"[ENCODING] Computing carrier frequencies via method='{freq_method}' (num_freqs={args.num_freqs})...")
    freq_bands = compute_scene_frequencies(
        images_t[i_train], num_freqs=args.num_freqs, method=freq_method
    )
    print(f"[ENCODING] Carrier frequency bands: {freq_bands.tolist()}")

    # Build positional encoders
    encoder_pts = PositionalEncoder(
        num_freqs=args.num_freqs,
        freq_bands=freq_bands,
        input_dim=3,
    ).to(device)

    encoder_views = PositionalEncoder(
        num_freqs=args.num_freqs_views,
        input_dim=3,
    ).to(device)

    # Build primary (coarse) NeRF model
    model = NeRF(
        d_input=encoder_pts.out_dim,
        d_dir=encoder_views.out_dim,
        net_depth=args.netdepth,
        net_width=args.netwidth,
    ).to(device)

    grad_vars = list(model.parameters())

    # Build optional hierarchical fine model
    model_fine: Optional[NeRF] = None
    if args.n_importance > 0:
        model_fine = NeRF(
            d_input=encoder_pts.out_dim,
            d_dir=encoder_views.out_dim,
            net_depth=args.netdepth_fine,
            net_width=args.netwidth_fine,
        ).to(device)
        grad_vars += list(model_fine.parameters())

    # Optimizer
    optimizer = torch.optim.Adam(grad_vars, lr=args.lrate, betas=(0.9, 0.999))

    start_step = 0
    checkpoint_path = os.path.join(exp_dir, "checkpoint.tar")
    if not args.no_reload and os.path.exists(checkpoint_path):
        print(f"[CKPT] Reloading existing checkpoint from {checkpoint_path}...")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        start_step = ckpt.get("global_step", 0)
        model.load_state_dict(ckpt["network_state_dict"])
        if model_fine is not None and "network_fine_state_dict" in ckpt:
            model_fine.load_state_dict(ckpt["network_fine_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print(f"[CKPT] Resumed from iteration {start_step}")

    # Pre-generate training rays
    print("[INIT] Pre-generating camera rays for training split...")
    rays_o_list = []
    rays_d_list = []
    rgb_list = []
    for idx in i_train:
        ro, rd = get_rays(H, W, focal, poses_t[idx])
        rays_o_list.append(ro.reshape(-1, 3))
        rays_d_list.append(rd.reshape(-1, 3))
        rgb_list.append(images_t[idx].reshape(-1, 3))

    all_rays_o = torch.cat(rays_o_list, dim=0)
    all_rays_d = torch.cat(rays_d_list, dim=0)
    all_target_rgb = torch.cat(rgb_list, dim=0)
    num_total_rays = all_rays_o.shape[0]
    print(f"[INIT] Prepared {num_total_rays} total training rays across {len(i_train)} views.")

    # Ray batch shuffling state
    perm = torch.randperm(num_total_rays)
    batch_idx = 0

    print(f"[TRAIN] Starting training for {args.n_iters} iterations (batch_size={args.batch_size})...")
    final_loss = 0.0
    final_psnr = 0.0
    t_train_start = time.time()
    train_history = []
    val_history = []
    i_val_freq = getattr(args, "i_val", 500)
    history_path = os.path.join(exp_dir, "history.json")

    def _eval_single_val() -> float:
        if len(i_val) == 0:
            return float("nan")
        val_idx = int(i_val[0])
        ro_val, rd_val = get_rays(H, W, focal, poses_t[val_idx])
        ro_flat = ro_val.reshape(-1, 3)
        rd_flat = rd_val.reshape(-1, 3)
        gt_val = images_t[val_idx].to(device)
        rgb_chunks = []
        with torch.no_grad():
            for c_start in range(0, ro_flat.shape[0], args.chunk):
                ret_val = render_rays(
                    ray_batch=(
                        ro_flat[c_start : c_start + args.chunk].to(device),
                        rd_flat[c_start : c_start + args.chunk].to(device),
                    ),
                    network=model,
                    network_fine=model_fine,
                    n_samples=args.n_samples,
                    n_importance=args.n_importance,
                    near=args.near,
                    far=args.far,
                    perturb=0.0,
                    raw_noise_std=0.0,
                    white_bkgd=args.white_bkgd,
                    encoder_pts=encoder_pts,
                    encoder_views=encoder_views,
                    chunk=args.chunk,
                )
                rgb_chunks.append(ret_val["rgb_map"])
        pred_val = torch.cat(rgb_chunks, dim=0).reshape(H, W, 3)
        mse_val = torch.mean((pred_val - gt_val) ** 2)
        return float((-10.0 * torch.log10(torch.clamp(mse_val, min=1e-10))).item())

    for step in range(start_step + 1, args.n_iters + 1):
        # Exponential learning rate decay
        decay_rate = 0.1
        decay_steps = args.lrate_decay * 1000
        new_lrate = args.lrate * (decay_rate ** (step / decay_steps))
        for param_group in optimizer.param_groups:
            param_group["lr"] = new_lrate

        # Get mini-batch of rays
        if batch_idx + args.batch_size > num_total_rays:
            perm = torch.randperm(num_total_rays)
            batch_idx = 0

        selected = perm[batch_idx : batch_idx + args.batch_size]
        batch_idx += args.batch_size

        batch_ro = all_rays_o[selected].to(device)
        batch_rd = all_rays_d[selected].to(device)
        batch_target = all_target_rgb[selected].to(device)

        loss, psnr = run_training_step(
            model=model,
            optimizer=optimizer,
            rays_o=batch_ro,
            rays_d=batch_rd,
            target_rgb=batch_target,
            encoder_pts=encoder_pts,
            encoder_views=encoder_views,
            model_fine=model_fine,
            n_samples=args.n_samples,
            n_importance=args.n_importance,
            near=args.near,
            far=args.far,
            perturb=args.perturb,
            raw_noise_std=args.raw_noise_std,
            white_bkgd=args.white_bkgd,
            chunk=args.chunk,
        )

        final_loss = loss.item()
        final_psnr = psnr.item()
        elapsed_s = time.time() - t_train_start

        # Console logging
        if step % args.i_print == 0 or step == 1 or step == args.n_iters:
            train_history.append({
                "step": step,
                "elapsed_s": elapsed_s,
                "loss": final_loss,
                "psnr": final_psnr,
                "lr": new_lrate,
            })
            print(
                f"[TRAIN] Iter {step:05d}/{args.n_iters:05d} | "
                f"Loss: {final_loss:.6f} | PSNR: {final_psnr:.2f} dB | "
                f"LR: {new_lrate:.2e} | t={elapsed_s:.1f}s"
            )

        # Validation evaluation
        if i_val_freq > 0 and (step % i_val_freq == 0 or step == 1 or step == args.n_iters):
            val_psnr = _eval_single_val()
            val_history.append({
                "step": step,
                "elapsed_s": time.time() - t_train_start,
                "val_psnr": val_psnr,
            })
            print(f"[VAL]   Iter {step:05d}/{args.n_iters:05d} | Val PSNR: {val_psnr:.2f} dB")

        # Checkpoint saving
        if step % args.i_weights == 0 or step == args.n_iters:
            ckpt_data = {
                "global_step": step,
                "network_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "freq_bands": getattr(encoder_pts, "freq_bands", None),
                "args": vars(args) if hasattr(args, "__dict__") else args,
                "hwf": (int(H), int(W), float(focal)),
            }
            if model_fine is not None:
                ckpt_data["network_fine_state_dict"] = model_fine.state_dict()

            step_ckpt = os.path.join(exp_dir, f"{step:06d}.tar")
            torch.save(ckpt_data, step_ckpt)
            latest_ckpt = os.path.join(exp_dir, "checkpoint.tar")
            torch.save(ckpt_data, latest_ckpt)
            with open(history_path, "w", encoding="utf-8") as hf:
                json.dump(
                    {
                        "expname": args.expname,
                        "encoding_type": args.encoding_type,
                        "freq_method": freq_method,
                        "freq_bands": freq_bands.tolist(),
                        "seed": seed,
                        "train": train_history,
                        "val": val_history,
                    },
                    hf,
                    indent=2,
                )
            print(f"[CKPT] Saved checkpoint to {step_ckpt}")

    print("[TRAIN] Training complete.")
    return {
        "model": model,
        "model_fine": model_fine,
        "encoder_pts": encoder_pts,
        "encoder_views": encoder_views,
        "final_loss": final_loss,
        "final_psnr": final_psnr,
        "history_path": history_path,
    }


def main() -> None:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
