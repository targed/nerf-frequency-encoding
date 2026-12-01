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

def compute_radial_frequencies(
    images: torch.Tensor,
    num_freqs: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes radial frequencies from a batch of images using FFT.

    Args:
        images: Tensor of shape (N, H, W, C) or (N, H, W) in [0, 1].
        num_freqs: Number of frequencies L to return.
    """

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
    return radii, profile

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
        radii, profile = compute_radial_frequencies(images, num_freqs=num_freqs)
        # Exclude DC component (radius 0) from sampling carrier frequencies if possible
        if len(radii) > 1:
            radii_non_dc = radii[1:]
            profile_non_dc = profile[1:]
        else:
            radii_non_dc = radii
            profile_non_dc = profile

        sampled = inverse_transform_sample(profile_non_dc, radii_non_dc, num_samples=num_freqs)
        return torch.tensor(sampled, dtype=torch.float32)

    raise ValueError(f"Unknown frequency computation method: {method}")

def low_pass_filter(images, sigma) -> torch.Tensor:
    """
    Apply a Gaussian low-pass filter to a batch of RGB images.

    Parameters
    ----------
    images : torch.Tensor
        Input images with shape (N, H, W, 3).
    sigma : float
        Gaussian cutoff frequency. Larger values retain more detail.

    Returns
    -------
    filtered_images : torch.Tensor
        Low-pass filtered images with the same shape as input.
    """
    
    # Convert tensor to NumPy
    images_np = images.detach().cpu().numpy()

    N, H, W, C = images_np.shape

    # FFT over spatial dimensions only
    F = np.fft.fft2(images_np, axes=(1, 2))
    F_shifted = np.fft.fftshift(F, axes=(1, 2))

    # Frequency coordinates
    fy = np.fft.fftshift(np.fft.fftfreq(H))
    fx = np.fft.fftshift(np.fft.fftfreq(W))

    FX, FY = np.meshgrid(fx, fy)

    # Gaussian low-pass mask
    mask = np.exp(
        -(FX**2 + FY**2) / (2 * (sigma / H)**2)
    )

    # Apply filter to all images and channels
    F_filtered = F_shifted * mask[None, :, :, None]

    # Inverse FFT
    F_filtered = np.fft.ifftshift(F_filtered, axes=(1, 2))
    filtered_images = np.fft.ifft2(F_filtered, axes=(1, 2)).real
    filtered_images = torch.from_numpy(filtered_images.astype(np.float32))

    # Convert back to torch tensor for data return
    return filtered_images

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
    dummy_imgs = torch.rand(5, 256, 256, 3)
    #Low-pass filtering dummy images to simulate realistic scene frequency content
    dummy_imgs = low_pass_filter(dummy_imgs, sigma=10.0)
    #Calculating image fft profile for diagnostic plot
    radial, profile = compute_radial_frequencies(dummy_imgs, num_freqs=args.num_freqs)
    radial = radial[1:]  # Exclude DC component for plotting
    profile = profile[1:]  # Exclude DC component for plotting
    dyadic = compute_scene_frequencies(dummy_imgs, num_freqs=args.num_freqs, method="dyadic")
    empirical = compute_scene_frequencies(
        dummy_imgs, num_freqs=args.num_freqs, method="fft_empirical"
    )

    fig, (ax1,ax2) = plt.subplots(nrows=2, ncols=1,figsize=(10, 4))
    #Plotting frequency vs carrier frequency
    ax1.plot(dyadic.numpy(), "o-", label="Dyadic Baseline (2^k)")
    ax1.plot(empirical.numpy(), "s-", label="Empirical Fourier Inverse Sampling")
    ax1.set_title("NeRF Carrier Frequencies Comparison")
    ax1.set_xlabel("Frequency Carrier Index")
    ax1.set_ylabel("Frequency Magnitude")
    ax1.legend()
    ax1.grid(True)
    #Plotting image radial frequency distribution
    ax2.plot(radial, profile, "o-", color="purple")
    ax2.set_title("Image Radial Frequency Distribution")
    ax2.set_xlabel("Radial Frequency")
    ax2.set_ylabel("Magnitude")
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig(args.output_plot)
    plt.close(fig)
    
    print(f"Saved diagnostic plot to {args.output_plot}")


if __name__ == "__main__":
    main()
