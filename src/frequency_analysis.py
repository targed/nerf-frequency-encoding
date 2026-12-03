import argparse
import os
from typing import Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def radial_profile(spectrum_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Calculates radially averaged profile of a 2D centered Fourier spectrum.

    Args:
        spectrum_2d: 2D array of magnitude values, with zero-frequency at center.

    Returns:
        radii: 1D array of integer radial bins.
        profile: 1D array of mean magnitude at each radius.
    """
    if spectrum_2d.ndim != 2:
        raise ValueError(f"spectrum_2d must be a 2D array, got ndim={spectrum_2d.ndim}")

    h, w = spectrum_2d.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)

    tbin = np.bincount(r.ravel(), weights=spectrum_2d.ravel())
    nr = np.bincount(r.ravel())
    profile = tbin / np.maximum(nr, 1)
    radii = np.arange(len(profile))
    return radii, profile


def inverse_transform_sample(
    radial_profile_data: np.ndarray,
    freqs: np.ndarray,
    num_samples: int,
) -> np.ndarray:
    """Samples frequency carriers via inverse transform sampling over the empirical CDF.

    Args:
        radial_profile_data: 1D array representing spectral density.
        freqs: 1D array of frequencies corresponding to each radial bin.
        num_samples: Number of carrier frequencies L to sample.

    Returns:
        sampled_freqs: 1D array of selected carrier frequencies.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if len(radial_profile_data) != len(freqs):
        raise ValueError(
            f"radial_profile_data (len={len(radial_profile_data)}) and freqs "
            f"(len={len(freqs)}) must have matching length"
        )
    if len(freqs) == 0:
        return np.array([], dtype=np.float32)

    pdf = np.maximum(radial_profile_data, 0.0)
    total = np.sum(pdf)
    if total <= 1e-12:
        return np.linspace(freqs[0], freqs[-1], num_samples)

    pdf = pdf / total
    cdf = np.cumsum(pdf)
    cdf[-1] = 1.0

    # Quantiles spaced uniformly across (0, 1)
    quantiles = (np.arange(num_samples, dtype=np.float64) + 0.5) / float(num_samples)
    sampled_freqs = np.interp(quantiles, cdf, freqs)
    return sampled_freqs


def compute_radial_frequencies(
    images: torch.Tensor,
    num_freqs: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes mean radial FFT magnitude profile from a batch of images.

    Args:
        images: Tensor of shape (N, H, W, C) or (N, H, W) in [0, 1].
        num_freqs: Unused parameter kept for API compatibility with grant_b_dev.

    Returns:
        radii: 1D array of integer radial frequency bins.
        profile: 1D array of radially averaged FFT magnitudes.
    """
    del num_freqs
    if images.ndim == 2:
        gray = images.unsqueeze(0)
    elif images.ndim == 3:
        if images.shape[-1] in (3, 4):
            gray = (
                0.2989 * images[..., 0]
                + 0.5870 * images[..., 1]
                + 0.1140 * images[..., 2]
            ).unsqueeze(0)
        elif images.shape[-1] == 1:
            gray = images.squeeze(-1).unsqueeze(0)
        else:
            gray = images
    elif images.ndim == 4:
        if images.shape[-1] in (3, 4):
            gray = (
                0.2989 * images[..., 0]
                + 0.5870 * images[..., 1]
                + 0.1140 * images[..., 2]
            )
        elif images.shape[-1] == 1:
            gray = images.squeeze(-1)
        else:
            raise ValueError(f"Unexpected image shape: {images.shape}")
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D image tensor, got shape {images.shape}")

    gray_np = gray.detach().cpu().numpy()

    accumulated_spectrum = None
    for i in range(gray_np.shape[0]):
        f = np.fft.fft2(gray_np[i])
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        if accumulated_spectrum is None:
            accumulated_spectrum = magnitude
        else:
            accumulated_spectrum += magnitude
    accumulated_spectrum /= gray_np.shape[0]
    return radial_profile(accumulated_spectrum)


def low_pass_filter(images: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply a Gaussian low-pass filter to a batch of images.

    Args:
        images: Input images with shape (N, H, W, C).
        sigma: Gaussian cutoff width in frequency pixels.

    Returns:
        Low-pass filtered images with the same shape as input.
    """
    images_np = images.detach().cpu().numpy()
    _, h, w, _ = images_np.shape

    f = np.fft.fft2(images_np, axes=(1, 2))
    f_shifted = np.fft.fftshift(f, axes=(1, 2))

    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    fx_grid, fy_grid = np.meshgrid(fx, fy)

    mask = np.exp(-(fx_grid ** 2 + fy_grid ** 2) / (2.0 * (sigma / h) ** 2))
    f_filtered = f_shifted * mask[None, :, :, None]
    f_filtered = np.fft.ifftshift(f_filtered, axes=(1, 2))
    filtered_images = np.fft.ifft2(f_filtered, axes=(1, 2)).real
    return torch.from_numpy(filtered_images.astype(np.float32))


def compute_scene_frequencies(
    images: torch.Tensor,
    num_freqs: int = 10,
    method: str = "dyadic",
) -> torch.Tensor:
    """Computes frequency carriers for NeRF positional encoding.

    Args:
        images: Tensor of shape (N, H, W, C) or (N, H, W) in [0, 1].
        num_freqs: Number of frequencies L to return.
        method:
            - 'dyadic': baseline 2^k sequence.
            - 'fft_empirical': inverse-sampled from radial FFT magnitude, scaled to [1, 2^(L-1)].
            - 'fft_unscaled': inverse-sampled raw radial pixel bins without range scaling.

    Returns:
        Tensor of shape (num_freqs,) containing carrier frequencies.
    """
    if num_freqs <= 0:
        raise ValueError(f"num_freqs must be positive, got {num_freqs}")

    if method == "dyadic":
        return 2.0 ** torch.arange(num_freqs, dtype=torch.float32)

    if method in ("fft_empirical", "fft_unscaled"):
        radii, profile = compute_radial_frequencies(images, num_freqs=num_freqs)
        if len(radii) > 1:
            radii_non_dc = radii[1:]
            profile_non_dc = profile[1:]
        else:
            radii_non_dc = radii
            profile_non_dc = profile

        sampled = inverse_transform_sample(profile_non_dc, radii_non_dc, num_samples=num_freqs)
        if method == "fft_unscaled":
            return torch.tensor(sampled, dtype=torch.float32)

        # Normalize sampled frequencies to scale range [1.0, 2^(num_freqs-1)]
        spread = max(float(sampled.max() - sampled.min()), 1e-6)
        scaled_freqs = 1.0 + (sampled - sampled.min()) / spread * (
            2.0 ** (num_freqs - 1) - 1.0
        )
        return torch.tensor(scaled_freqs, dtype=torch.float32)

    raise ValueError(f"Unknown frequency computation method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Image Frequency Analysis Diagnostic CLI")
    parser.add_argument(
        "--num_freqs", type=int, default=10, help="Number of carrier frequencies"
    )
    parser.add_argument(
        "--datadir",
        type=str,
        default=None,
        help="Optional Blender dataset directory (e.g., data/nerf_synthetic/lego)",
    )
    parser.add_argument(
        "--output_plot",
        type=str,
        default="frequency_spectrum.png",
        help="Path to save diagnostic plot",
    )
    args = parser.parse_args()

    if args.datadir and os.path.exists(args.datadir):
        from src.load_blender import load_blender_data

        images, _, _, _, i_split = load_blender_data(args.datadir, half_res=True)
        if images.shape[-1] == 4:
            images = images[..., :3] * images[..., 3:] + (1.0 - images[..., 3:])
        imgs_t = torch.as_tensor(images[i_split[0]], dtype=torch.float32)
        source_label = os.path.basename(os.path.normpath(args.datadir))
    else:
        print(f"Generating synthetic frequency analysis diagnostic plot with L={args.num_freqs}...")
        imgs_t = low_pass_filter(torch.rand(5, 256, 256, 3), sigma=10.0)
        source_label = "Synthetic Low-Pass"

    radial, profile = compute_radial_frequencies(imgs_t, num_freqs=args.num_freqs)
    radial = radial[1:]
    profile = profile[1:]

    dyadic = compute_scene_frequencies(imgs_t, num_freqs=args.num_freqs, method="dyadic")
    empirical = compute_scene_frequencies(imgs_t, num_freqs=args.num_freqs, method="fft_empirical")
    unscaled = compute_scene_frequencies(imgs_t, num_freqs=args.num_freqs, method="fft_unscaled")

    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10, 6))
    ax1.plot(dyadic.numpy(), "o-", label="Dyadic Baseline (2^k)")
    ax1.plot(empirical.numpy(), "s-", label="Empirical FFT (Scaled [1, 2^(L-1)])")
    ax1.plot(unscaled.numpy(), "^--", label="Empirical FFT (Unscaled Pixel Radii)")
    ax1.set_title(f"NeRF Carrier Frequencies Comparison ({source_label})")
    ax1.set_xlabel("Frequency Carrier Index")
    ax1.set_ylabel("Frequency Scale")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(radial, profile, "-", color="purple", linewidth=1.5)
    ax2.set_title(f"Radial FFT Magnitude Distribution ({source_label})")
    ax2.set_xlabel("Radial Frequency (pixels)")
    ax2.set_ylabel("Mean Magnitude")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.output_plot, dpi=180)
    plt.close(fig)
    print(f"Saved diagnostic plot to {args.output_plot}")


if __name__ == "__main__":
    main()
