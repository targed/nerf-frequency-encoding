"""Smoke tests for NeRF training and evaluation pipelines."""

import os
import json
import pytest
import torch
from train import run_training_step, get_device, build_arg_parser, train
from evaluate import compute_metrics, render_eval_image, evaluate
from src.encoding import PositionalEncoder
from src.model import NeRF


def test_single_training_step():
    """Verify a single training step runs, computes loss and PSNR, and steps optimizer."""
    encoder_pts = PositionalEncoder(num_freqs=4, input_dim=3)
    encoder_views = PositionalEncoder(num_freqs=2, input_dim=3)
    model = NeRF(
        d_input=encoder_pts.out_dim,
        d_dir=encoder_views.out_dim,
        net_depth=4,
        net_width=64,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    rays_o = torch.zeros(16, 3)
    rays_d = torch.tensor([[0.0, 0.0, -1.0]]).expand(16, 3)
    target_rgb = torch.rand(16, 3)

    loss, psnr = run_training_step(
        model,
        optimizer,
        rays_o,
        rays_d,
        target_rgb,
        encoder_pts,
        encoder_views,
        n_samples=8,
    )
    assert not torch.isnan(loss)
    assert loss.item() > 0.0
    assert psnr.item() > 0.0


def test_training_step_with_fine_model():
    """Verify training step executes with coarse and fine hierarchical models."""
    encoder_pts = PositionalEncoder(num_freqs=3, input_dim=3)
    encoder_views = PositionalEncoder(num_freqs=2, input_dim=3)
    model = NeRF(d_input=encoder_pts.out_dim, d_dir=encoder_views.out_dim, net_depth=4, net_width=32)
    model_fine = NeRF(d_input=encoder_pts.out_dim, d_dir=encoder_views.out_dim, net_depth=4, net_width=32)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(model_fine.parameters()), lr=1e-3)

    rays_o = torch.zeros(8, 3)
    rays_d = torch.tensor([[0.0, 0.0, -1.0]]).expand(8, 3)
    target_rgb = torch.rand(8, 3)

    loss, psnr = run_training_step(
        model,
        optimizer,
        rays_o,
        rays_d,
        target_rgb,
        encoder_pts,
        encoder_views,
        model_fine=model_fine,
        n_samples=8,
        n_importance=8,
    )
    assert not torch.isnan(loss)
    assert loss.item() > 0.0
    assert psnr.item() > 0.0


def test_safe_device_selection():
    """Verify get_device safely returns CPU or CUDA without crashing on incompatible SM."""
    dev = get_device()
    assert isinstance(dev, torch.device)
    assert dev.type in ("cpu", "cuda")


def test_metrics_calculation():
    """Verify PSNR and SSIM computation."""
    img1 = torch.rand(32, 32, 3)
    # Identical images should have SSIM ~ 1.0 and high PSNR
    metrics_identical = compute_metrics(img1, img1)
    assert metrics_identical["ssim"] > 0.99
    assert metrics_identical["psnr"] > 40.0

    # Non-identical images
    img2 = torch.clamp(img1 + 0.1, 0.0, 1.0)
    metrics_diff = compute_metrics(img1, img2)
    assert metrics_diff["ssim"] < metrics_identical["ssim"]
    assert metrics_diff["psnr"] < metrics_identical["psnr"]


def test_config_loading_and_parser():
    """Verify configargparse correctly reads default config file."""
    parser = build_arg_parser()
    config_default = os.path.join(
        os.path.dirname(__file__), "..", "configs", "default.txt"
    )
    assert os.path.exists(config_default)
    args_def = parser.parse_args(["--config", config_default])
    assert args_def.expname == "lego_default_dyadic"
    assert args_def.encoding_type == "dyadic"
    assert args_def.num_freqs == 10
    assert args_def.n_iters == 1000

    config_custom = os.path.join(
        os.path.dirname(__file__), "..", "configs", "custom_frequency.txt"
    )
    assert os.path.exists(config_custom)
    args_cust = parser.parse_args(["--config", config_custom])
    assert args_cust.expname == "lego_adaptive_fft"
    assert args_cust.encoding_type == "empirical"
    assert args_cust.num_freqs == 10
    assert args_cust.n_iters == 1000


def test_end_to_end_train_and_evaluate(tmp_path):
    """Verify end-to-end training loop and subsequent evaluation workflow."""
    parser = build_arg_parser()
    base_args = [
        "--expname", "e2e_smoke",
        "--basedir", str(tmp_path),
        "--datadir", "data/tiny_lego",
        "--half_res",
        "--netdepth", "2",
        "--netwidth", "32",
        "--batch_size", "64",
        "--n_samples", "8",
        "--n_iters", "2",
        "--i_print", "1",
        "--i_weights", "2",
        "--encoding_type", "empirical",
        "--num_freqs", "4",
        "--num_freqs_views", "2",
    ]
    args = parser.parse_args(base_args)
    results = train(args)

    assert "model" in results
    assert results["final_loss"] > 0.0
    assert results["final_psnr"] > 0.0

    ckpt_path = tmp_path / "e2e_smoke" / "checkpoint.tar"
    assert ckpt_path.exists()

    # Run evaluation using the saved checkpoint
    render_out = tmp_path / "eval_out"
    eval_res = evaluate(
        checkpoint_path=str(ckpt_path),
        datadir="data/tiny_lego",
        split="test",
        half_res=True,
        testskip=2,
        output_dir=str(render_out),
        chunk=128,
    )

    assert "mean_psnr" in eval_res
    assert "mean_ssim" in eval_res
    assert "mean_lpips" in eval_res
    assert (tmp_path / "e2e_smoke" / "history.json").exists()
    assert eval_res["num_images"] > 0
    assert (render_out / "metrics.json").exists()
    with open(render_out / "metrics.json", "r", encoding="utf-8") as f:
        saved_metrics = json.load(f)
    assert saved_metrics["mean_psnr"] == eval_res["mean_psnr"]
