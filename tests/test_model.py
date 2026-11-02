"""Tests for NeRF model architecture and volumetric rendering pipeline."""

import pytest
import torch
from src.model import NeRF
from src.rendering import get_rays, raw2outputs, render_rays, sample_pdf
from src.encoding import PositionalEncoder


def test_nerf_forward():
    """Verify basic forward pass of NeRF network produces expected output shapes."""
    model = NeRF(d_input=63, d_dir=27, net_depth=4, net_width=64)
    x = torch.randn(10, 63)
    d = torch.randn(10, 27)
    rgb, sigma = model(x, d)
    assert rgb.shape == (10, 3)
    assert sigma.shape == (10, 1)


def test_get_rays():
    """Verify camera ray generation from intrinsic parameters and camera pose."""
    c2w = torch.eye(4)[:3, :]
    rays_o, rays_d = get_rays(32, 32, 50.0, c2w)
    assert rays_o.shape == (32, 32, 3)
    assert rays_d.shape == (32, 32, 3)


def test_nerf_multidimensional_input_and_skips():
    """Verify NeRF handles multi-dimensional inputs (e.g. per-ray samples) and skips."""
    model = NeRF(d_input=32, d_dir=16, net_depth=6, net_width=64, skips=[3])
    x = torch.randn(4, 16, 32, requires_grad=True)
    d = torch.randn(4, 16, 16, requires_grad=True)
    rgb, sigma = model(x, d)
    assert rgb.shape == (4, 16, 3)
    assert sigma.shape == (4, 16, 1)

    loss = rgb.sum() + sigma.sum()
    loss.backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    assert d.grad is not None and not torch.isnan(d.grad).any()


def test_nerf_direction_broadcasting():
    """Verify NeRF accepts per-ray direction tensor with per-sample point coordinates."""
    model = NeRF(d_input=24, d_dir=12, net_depth=4, net_width=32)
    x = torch.randn(8, 16, 24)
    d = torch.randn(8, 12)  # Per-ray directions
    rgb, sigma = model(x, d)
    assert rgb.shape == (8, 16, 3)
    assert sigma.shape == (8, 16, 1)


def test_raw2outputs():
    """Verify volume rendering quadrature outputs and backgrounds."""
    n_rays = 5
    n_samples = 12
    raw = torch.rand(n_rays, n_samples, 4)
    z_vals = torch.linspace(2.0, 6.0, n_samples).unsqueeze(0).expand(n_rays, n_samples)
    rays_d = torch.tensor([[0.0, 0.0, -1.0]]).expand(n_rays, 3)

    # Black background
    rgb_map, depth_map, acc_map, weights = raw2outputs(
        raw, z_vals, rays_d, raw_noise_std=0.0, white_bkgd=False
    )
    assert rgb_map.shape == (n_rays, 3)
    assert depth_map.shape == (n_rays,)
    assert acc_map.shape == (n_rays,)
    assert weights.shape == (n_rays, n_samples)
    assert torch.all(acc_map >= 0.0) and torch.all(acc_map <= 1.0 + 1e-5)
    assert torch.all(weights >= 0.0)

    # White background
    rgb_map_white, _, _, _ = raw2outputs(
        raw, z_vals, rays_d, raw_noise_std=0.0, white_bkgd=True
    )
    assert rgb_map_white.shape == (n_rays, 3)
    assert torch.all(rgb_map_white >= rgb_map - 1e-6)


def test_sample_pdf():
    """Verify inverse transform sampling on piecewise constant distribution."""
    n_rays = 4
    n_bins = 10
    bins = torch.linspace(1.0, 5.0, n_bins).unsqueeze(0).expand(n_rays, n_bins)
    weights = torch.ones(n_rays, n_bins - 1)  # Uniform distribution
    samples = sample_pdf(bins, weights, n_samples=16, det=True)
    assert samples.shape == (n_rays, 16)
    assert torch.all(samples >= 1.0) and torch.all(samples <= 5.0)


def test_render_rays_coarse_pipeline():
    """Verify complete render_rays pipeline with coarse network and positional encodings."""
    encoder_pts = PositionalEncoder(num_freqs=4, input_dim=3)
    encoder_views = PositionalEncoder(num_freqs=2, input_dim=3)
    model = NeRF(
        d_input=encoder_pts.out_dim,
        d_dir=encoder_views.out_dim,
        net_depth=4,
        net_width=32,
    )

    n_rays = 8
    rays_o = torch.zeros(n_rays, 3)
    rays_d = torch.tensor([[0.0, 0.0, -1.0]]).expand(n_rays, 3)

    result = render_rays(
        ray_batch=(rays_o, rays_d),
        network=model,
        n_samples=16,
        near=1.0,
        far=5.0,
        encoder_pts=encoder_pts,
        encoder_views=encoder_views,
    )

    assert "rgb_map" in result
    assert "depth_map" in result
    assert "acc_map" in result
    assert "weights" in result
    assert "z_vals" in result

    assert result["rgb_map"].shape == (n_rays, 3)
    assert result["depth_map"].shape == (n_rays,)
    assert result["acc_map"].shape == (n_rays,)
    assert result["weights"].shape == (n_rays, 16)
    assert result["z_vals"].shape == (n_rays, 16)

    # Verify gradients propagate to network parameters
    loss = result["rgb_map"].sum()
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None


def test_render_rays_hierarchical():
    """Verify render_rays with coarse and fine networks."""
    encoder_pts = PositionalEncoder(num_freqs=3, input_dim=3)
    encoder_views = PositionalEncoder(num_freqs=2, input_dim=3)
    model_coarse = NeRF(
        d_input=encoder_pts.out_dim,
        d_dir=encoder_views.out_dim,
        net_depth=4,
        net_width=32,
    )
    model_fine = NeRF(
        d_input=encoder_pts.out_dim,
        d_dir=encoder_views.out_dim,
        net_depth=4,
        net_width=32,
    )

    n_rays = 6
    rays_o = torch.zeros(n_rays, 3)
    rays_d = torch.tensor([[0.0, 1.0, 0.0]]).expand(n_rays, 3)

    result = render_rays(
        ray_batch=(rays_o, rays_d),
        network=model_coarse,
        network_fine=model_fine,
        n_samples=8,
        n_importance=8,
        near=0.5,
        far=4.0,
        encoder_pts=encoder_pts,
        encoder_views=encoder_views,
    )

    assert "rgb_map" in result
    assert "rgb0" in result
    assert "depth_map" in result
    assert "depth0" in result
    assert "acc_map" in result
    assert "acc0" in result
    assert result["rgb_map"].shape == (n_rays, 3)
    assert result["rgb0"].shape == (n_rays, 3)
    assert result["z_vals"].shape == (n_rays, 16)  # 8 coarse + 8 fine
