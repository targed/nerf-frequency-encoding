import argparse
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
        radial_profile_data: 1D array representing spectral power density.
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


def compute_scene_frequencies(
    images: torch.Tensor,
    num_freqs: int = 10,
    method: str = "dyadic",
) -> torch.Tensor:
    """Computes frequency carriers for NeRF positional encoding.

    Args:
        images: Tensor of shape (N, H, W, C) or (N, H, W) in [0, 1].
        num_freqs: Number of frequencies L to return.
        method: 'dyadic' for baseline 2^k, or 'fft_empirical' for Fourier-sampled frequencies.

    Returns:
        Tensor of shape (num_freqs,) containing carrier frequencies.
    """
    if num_freqs <= 0:
        raise ValueError(f"num_freqs must be positive, got {num_freqs}")

    if method == "dyadic":
        return 2.0 ** torch.arange(num_freqs, dtype=torch.float32)

    if method == "fft_empirical":
        # Convert to grayscale numpy images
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

        radii, profile = radial_profile(accumulated_spectrum)
        # Exclude DC component (radius 0) from sampling carrier frequencies if possible
        if len(radii) > 1:
            radii_non_dc = radii[1:]
            profile_non_dc = profile[1:]
        else:
            radii_non_dc = radii
            profile_non_dc = profile

        sampled = inverse_transform_sample(profile_non_dc, radii_non_dc, num_samples=num_freqs)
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
        "--output_plot",
        type=str,
        default="frequency_spectrum.png",
        help="Path to save diagnostic plot",
    )
    args = parser.parse_args()

    print(f"Generating synthetic frequency analysis diagnostic plot with L={args.num_freqs}...")
    dummy_imgs = torch.rand(5, 64, 64, 3)
    dyadic = compute_scene_frequencies(dummy_imgs, num_freqs=args.num_freqs, method="dyadic")
    empirical = compute_scene_frequencies(
        dummy_imgs, num_freqs=args.num_freqs, method="fft_empirical"
    )

    plt.figure(figsize=(10, 4))
    plt.plot(dyadic.numpy(), "o-", label="Dyadic Baseline (2^k)")
    plt.plot(empirical.numpy(), "s-", label="Empirical Fourier Inverse Sampling")
    plt.title("NeRF Carrier Frequencies Comparison")
    plt.xlabel("Frequency Carrier Index")
    plt.ylabel("Frequency Magnitude")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.output_plot)
    plt.close()
    print(f"Saved diagnostic plot to {args.output_plot}")


if __name__ == "__main__":
    main()
