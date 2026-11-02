"""Volumetric rendering and camera ray generation functions for NeRF."""

from typing import Any, Callable, Dict, Optional, Tuple, Union
import torch
import torch.nn as nn


def get_rays(
    H: int,
    W: int,
    focal: float,
    c2w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generates ray origins and viewing directions for all camera pixels.

    Uses OpenGL camera convention where camera looks down the negative z-axis,
    with x pointing right and y pointing up.

    Args:
        H: Target image height in pixels.
        W: Target image width in pixels.
        focal: Camera focal length in pixels.
        c2w: Camera-to-world transformation matrix of shape (3, 4) or (4, 4).

    Returns:
        rays_o: Ray origins in world coordinates of shape (H, W, 3).
        rays_d: Ray viewing directions in world coordinates of shape (H, W, 3).
    """
    c2w = torch.as_tensor(c2w, dtype=torch.float32)

    # Pixel coordinate grid centered on pixel centers
    i, j = torch.meshgrid(
        torch.linspace(0, W - 1, W, device=c2w.device, dtype=c2w.dtype),
        torch.linspace(0, H - 1, H, device=c2w.device, dtype=c2w.dtype),
        indexing="xy",
    )

    # Camera coordinate directions: x right, y down -> negated for OpenGL, z negative
    dirs = torch.stack(
        [(i - W * 0.5) / focal, -(j - H * 0.5) / focal, -torch.ones_like(i)],
        dim=-1,
    )

    # Transform ray directions from camera to world coordinates (dirs @ R^T == (R @ dirs)^T)
    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)

    # Ray origin is camera position in world coordinates (c2w translation component)
    rays_o = c2w[:3, -1].expand(rays_d.shape)

    return rays_o, rays_d


def raw2outputs(
    raw: torch.Tensor,
    z_vals: torch.Tensor,
    rays_d: torch.Tensor,
    raw_noise_std: float = 0.0,
    white_bkgd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transforms raw model predictions into rendered pixel colors using volume rendering.

    Args:
        raw: Model output tensor of shape (..., N_samples, 4) where [..., :3] is RGB
             and [..., 3] is raw volume density.
        z_vals: Sample distances along rays of shape (..., N_samples).
        rays_d: Ray directions tensor of shape (..., 3).
        raw_noise_std: Standard deviation of regularizing noise added to density.
        white_bkgd: If True, assumes white background; otherwise black.

    Returns:
        rgb_map: Integrated pixel RGB color of shape (..., 3).
        depth_map: Estimated distance/depth along each ray of shape (...).
        acc_map: Accumulated ray opacity / transmittance weight sum of shape (...).
        weights: Quadrature weights assigned to each sample along rays of shape (..., N_samples).
    """
    # Sample step lengths between consecutive sample points
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    # Set final segment distance to large value (infinity approximation)
    last_dist = torch.tensor([1e10], device=z_vals.device, dtype=z_vals.dtype)
    dists = torch.cat([dists, last_dist.expand(dists[..., :1].shape)], dim=-1)
    # Scale distances by ray direction norm to convert z-depths to Euclidean distances
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)

    rgb = raw[..., :3]

    noise = 0.0
    if raw_noise_std > 0.0:
        noise = torch.randn(raw[..., 3].shape, device=raw.device, dtype=raw.dtype) * raw_noise_std

    # Alpha composite opacity: 1 - exp(-sigma * delta)
    alpha = 1.0 - torch.exp(-torch.relu(raw[..., 3] + noise) * dists)

    # Transmittance: T_i = prod_{j=1}^{i-1} (1 - alpha_j)
    transmittance_prefix = torch.ones((*alpha.shape[:-1], 1), device=alpha.device, dtype=alpha.dtype)
    transmittance = torch.cumprod(
        torch.cat([transmittance_prefix, torch.clamp(1.0 - alpha + 1e-10, min=0.0, max=1.0)], dim=-1),
        dim=-1,
    )[..., :-1]

    weights = alpha * transmittance

    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
    depth_map = torch.sum(weights * z_vals, dim=-1)
    acc_map = torch.sum(weights, dim=-1)

    if white_bkgd:
        rgb_map = rgb_map + (1.0 - acc_map[..., None])

    return rgb_map, depth_map, acc_map, weights


def sample_pdf(
    bins: torch.Tensor,
    weights: torch.Tensor,
    n_samples: int,
    det: bool = False,
) -> torch.Tensor:
    """Hierarchical sampling from a 1D piecewise constant distribution along rays.

    Args:
        bins: Bin boundaries of shape (..., N_bins).
        weights: Probability weights for intervals between bins of shape (..., N_bins - 1).
        n_samples: Number of samples to draw.
        det: If True, draw deterministic uniformly-spaced samples; otherwise random.

    Returns:
        samples: Sampled locations along rays of shape (..., n_samples).
    """
    weights = weights + 1e-5  # Prevent division by zero and NaNs
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)

    # Sample uniform values across [0, 1]
    if det:
        u = torch.linspace(0.0, 1.0, steps=n_samples, device=weights.device, dtype=weights.dtype)
        u = u.expand(list(cdf.shape[:-1]) + [n_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [n_samples], device=weights.device, dtype=weights.dtype)

    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.clamp(inds - 1, min=0)
    above = torch.clamp(inds, max=cdf.shape[-1] - 1)
    inds_g = torch.stack([below, above], dim=-1)

    matched_shape = list(inds_g.shape[:-1]) + [cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(-2).expand(matched_shape), -1, inds_g)
    bins_g = torch.gather(bins.unsqueeze(-2).expand(matched_shape), -1, inds_g)

    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])

    return samples


def render_rays(
    ray_batch: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]],
    network: nn.Module,
    network_fine: Optional[nn.Module] = None,
    n_samples: int = 64,
    n_importance: int = 0,
    near: float = 0.0,
    far: float = 1.0,
    perturb: float = 0.0,
    raw_noise_std: float = 0.0,
    white_bkgd: bool = False,
    encoder_pts: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    encoder_views: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    chunk: int = 1024 * 32,
    **kwargs: Any,
) -> Dict[str, torch.Tensor]:
    """Renders a batch of rays using coarse and optional fine NeRF networks.

    Args:
        ray_batch: Ray origins and directions. Can be:
            - Tuple or List of (rays_o, rays_d, [near], [far])
            - Dict containing 'rays_o' and 'rays_d' (and optionally 'near', 'far')
            - Tensor of shape (N, 6) or (N, 8)
        network: Primary / coarse NeRF MLP.
        network_fine: Optional fine NeRF MLP for hierarchical sampling.
        n_samples: Number of coarse samples along each ray.
        n_importance: Number of additional fine samples along each ray.
        near: Near clipping distance plane.
        far: Far clipping distance plane.
        perturb: Perturbation factor for stratified sampling (0.0 for deterministic).
        raw_noise_std: Standard deviation of noise added to raw density predictions.
        white_bkgd: If True, composite with white background; else black.
        encoder_pts: Callable PositionalEncoder for 3D coordinates.
        encoder_views: Callable PositionalEncoder for viewing directions.
        chunk: Batch size for querying network to avoid GPU out-of-memory.
        **kwargs: Parameter aliases (e.g. N_samples, N_importance, network_fn).

    Returns:
        Dictionary containing:
            - 'rgb_map': Rendered RGB color tensor (..., 3)
            - 'depth_map': Estimated depth map (...)
            - 'acc_map': Accumulated opacity map (...)
            - 'weights': Rendering weights assigned to sample points
            - 'z_vals': Sampled distances along each ray
            - 'rgb0', 'depth0', 'acc0': Coarse outputs (when network_fine is used)
    """
    # Parameter aliases
    if "N_samples" in kwargs:
        n_samples = kwargs["N_samples"]
    if "N_importance" in kwargs:
        n_importance = kwargs["N_importance"]
    if "network_fn" in kwargs and network is None:
        network = kwargs["network_fn"]

    # Unpack ray batch
    if isinstance(ray_batch, dict):
        rays_o = ray_batch["rays_o"]
        rays_d = ray_batch["rays_d"]
        near = ray_batch.get("near", near)
        far = ray_batch.get("far", far)
    elif isinstance(ray_batch, (tuple, list)):
        rays_o = ray_batch[0]
        rays_d = ray_batch[1]
        if len(ray_batch) > 2:
            near = ray_batch[2]
        if len(ray_batch) > 3:
            far = ray_batch[3]
    elif torch.is_tensor(ray_batch):
        rays_o = ray_batch[..., :3]
        rays_d = ray_batch[..., 3:6]
        if ray_batch.shape[-1] >= 8:
            near = ray_batch[..., 6:7]
            far = ray_batch[..., 7:8]
    else:
        raise TypeError(f"Unsupported ray_batch type: {type(ray_batch)}")

    orig_shape = rays_o.shape[:-1]
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)
    n_rays = rays_o.shape[0]

    # Format near and far bounds
    if isinstance(near, (int, float)):
        near_t = torch.full((n_rays, 1), float(near), device=rays_o.device, dtype=rays_o.dtype)
    else:
        near_t = torch.as_tensor(near, device=rays_o.device, dtype=rays_o.dtype).reshape(n_rays, 1)

    if isinstance(far, (int, float)):
        far_t = torch.full((n_rays, 1), float(far), device=rays_o.device, dtype=rays_o.dtype)
    else:
        far_t = torch.as_tensor(far, device=rays_o.device, dtype=rays_o.dtype).reshape(n_rays, 1)

    # Normalized viewing directions
    viewdirs = rays_d / (torch.norm(rays_d, dim=-1, keepdim=True) + 1e-10)

    # Coarse stratified sampling along rays
    t_vals = torch.linspace(0.0, 1.0, steps=n_samples, device=rays_o.device, dtype=rays_o.dtype)
    z_vals = near_t * (1.0 - t_vals) + far_t * t_vals

    if perturb > 0.0:
        mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
        lower = torch.cat([z_vals[..., :1], mids], dim=-1)
        t_rand = torch.rand(z_vals.shape, device=rays_o.device, dtype=rays_o.dtype)
        z_vals = lower + (upper - lower) * t_rand

    # Helper function to evaluate network in chunks
    def run_network(
        net: nn.Module,
        pts_coords: torch.Tensor,
        view_coords: torch.Tensor,
    ) -> torch.Tensor:
        pts_flat = pts_coords.reshape(-1, 3)
        embedded_pts = encoder_pts(pts_flat) if encoder_pts is not None else pts_flat

        view_flat = view_coords.reshape(-1, 3)
        embedded_dirs = encoder_views(view_flat) if encoder_views is not None else view_flat

        total_pts = embedded_pts.shape[0]
        if chunk is not None and chunk > 0 and total_pts > chunk:
            rgb_list = []
            alpha_list = []
            for i in range(0, total_pts, chunk):
                pts_slice = embedded_pts[i : i + chunk]
                dir_slice = embedded_dirs[i : i + chunk]
                rgb_c, alpha_c = net(pts_slice, dir_slice)
                rgb_list.append(rgb_c)
                alpha_list.append(alpha_c)
            rgb_out = torch.cat(rgb_list, dim=0)
            alpha_out = torch.cat(alpha_list, dim=0)
        else:
            rgb_out, alpha_out = net(embedded_pts, embedded_dirs)

        raw_out = torch.cat([rgb_out, alpha_out], dim=-1)
        return raw_out.reshape(*pts_coords.shape[:-1], 4)

    # Compute 3D sample point coordinates
    pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
    dirs = viewdirs[..., None, :].expand(pts.shape)

    # Evaluate coarse network
    raw_coarse = run_network(network, pts, dirs)
    rgb_map, depth_map, acc_map, weights = raw2outputs(
        raw_coarse, z_vals, rays_d, raw_noise_std=raw_noise_std, white_bkgd=white_bkgd
    )

    outputs: Dict[str, torch.Tensor] = {}

    # Fine model hierarchical sampling
    if network_fine is not None and n_importance > 0:
        outputs["rgb0"] = rgb_map.reshape(*orig_shape, 3) if len(orig_shape) > 1 else rgb_map
        outputs["depth0"] = depth_map.reshape(*orig_shape) if len(orig_shape) > 1 else depth_map
        outputs["acc0"] = acc_map.reshape(*orig_shape) if len(orig_shape) > 1 else acc_map

        # Sample additional points from coarse weights PDF
        if weights.shape[-1] <= 2:
            raise ValueError("Hierarchical fine sampling requires n_samples > 2")
        z_vals_mid = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        w = weights[..., 1:-1]
        b = z_vals_mid

        z_samples = sample_pdf(b, w, n_importance, det=(perturb == 0.0))
        z_samples = z_samples.detach()

        z_vals_all, _ = torch.sort(torch.cat([z_vals, z_samples], dim=-1), dim=-1)
        pts_fine = rays_o[..., None, :] + rays_d[..., None, :] * z_vals_all[..., :, None]
        dirs_fine = viewdirs[..., None, :].expand(pts_fine.shape)

        raw_fine = run_network(network_fine, pts_fine, dirs_fine)
        rgb_map, depth_map, acc_map, weights = raw2outputs(
            raw_fine, z_vals_all, rays_d, raw_noise_std=raw_noise_std, white_bkgd=white_bkgd
        )
        outputs["z_vals"] = z_vals_all
    else:
        outputs["z_vals"] = z_vals

    outputs["rgb_map"] = rgb_map.reshape(*orig_shape, 3) if len(orig_shape) > 1 else rgb_map
    outputs["depth_map"] = depth_map.reshape(*orig_shape) if len(orig_shape) > 1 else depth_map
    outputs["acc_map"] = acc_map.reshape(*orig_shape) if len(orig_shape) > 1 else acc_map
    outputs["weights"] = weights

    return outputs
