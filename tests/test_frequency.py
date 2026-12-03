import os
import subprocess
import sys
import numpy as np
import pytest
import torch

from src.frequency_analysis import (
    compute_radial_frequencies,
    compute_scene_frequencies,
    inverse_transform_sample,
    low_pass_filter,
    radial_profile,
)


def test_compute_frequencies_dyadic():
    mock_images = torch.rand(4, 32, 32, 3)
    freqs = compute_scene_frequencies(mock_images, num_freqs=8, method="dyadic")
    assert freqs.shape == (8,)
    assert (freqs > 0).all()
    # Check dyadic progression: 2^0, 2^1, ..., 2^7
    expected = 2.0 ** torch.arange(8)
    assert torch.allclose(freqs, expected)


def test_radial_profile_calculation():
    # Symmetric 2D impulse pattern
    spectrum = np.zeros((31, 31))
    spectrum[15, 15] = 10.0
    radii, profile = radial_profile(spectrum)
    assert len(radii) == len(profile)
    assert radii[0] == 0
    assert profile[0] == 10.0


def test_inverse_transform_sampling():
    freqs = np.linspace(1, 10, 100)
    # Uniform density distribution
    density = np.ones_like(freqs)
    sampled = inverse_transform_sample(density, freqs, num_samples=5)
    assert len(sampled) == 5
    assert (sampled >= 1).all() and (sampled <= 10).all()
    # Should be monotonically increasing
    assert np.all(np.diff(sampled) > 0)


def test_compute_frequencies_fft_empirical_rgb():
    torch.manual_seed(42)
    mock_images = torch.rand(4, 32, 32, 3)
    num_freqs = 6
    freqs = compute_scene_frequencies(mock_images, num_freqs=num_freqs, method="fft_empirical")
    assert isinstance(freqs, torch.Tensor)
    assert freqs.dtype == torch.float32
    assert freqs.shape == (num_freqs,)
    assert (freqs > 0).all()
    # Should scale up to 2^(num_freqs - 1)
    max_expected = 2.0 ** (num_freqs - 1)
    assert freqs.min() >= 1.0 - 1e-5
    assert freqs.max() <= max_expected + 1e-5
    # Should be monotonically non-decreasing
    diffs = torch.diff(freqs)
    assert (diffs >= 0).all()


def test_compute_frequencies_fft_empirical_rgba():
    mock_images = torch.rand(2, 16, 16, 4)
    freqs = compute_scene_frequencies(mock_images, num_freqs=4, method="fft_empirical")
    assert freqs.shape == (4,)
    assert (freqs > 0).all()


def test_compute_frequencies_fft_empirical_grayscale():
    # Shape (N, H, W, 1)
    mock_images_1ch = torch.rand(2, 16, 16, 1)
    freqs_1ch = compute_scene_frequencies(mock_images_1ch, num_freqs=4, method="fft_empirical")
    assert freqs_1ch.shape == (4,)

    # Shape (N, H, W)
    mock_images_2d = torch.rand(2, 16, 16)
    freqs_2d = compute_scene_frequencies(mock_images_2d, num_freqs=4, method="fft_empirical")
    assert freqs_2d.shape == (4,)


def test_inverse_transform_sample_zero_pdf():
    freqs = np.linspace(1, 10, 50)
    density = np.zeros_like(freqs)
    sampled = inverse_transform_sample(density, freqs, num_samples=5)
    assert len(sampled) == 5
    assert np.allclose(sampled, np.linspace(1, 10, 5))


def test_compute_frequencies_invalid_method():
    mock_images = torch.rand(2, 16, 16, 3)
    with pytest.raises(ValueError, match="Unknown frequency computation method"):
        compute_scene_frequencies(mock_images, method="unknown_method")


def test_compute_frequencies_invalid_num_freqs():
    mock_images = torch.rand(2, 16, 16, 3)
    with pytest.raises(ValueError, match="num_freqs must be positive"):
        compute_scene_frequencies(mock_images, num_freqs=0)


def test_cli_diagnostic(tmp_path):
    output_plot = tmp_path / "test_spectrum.png"
    cmd = [
        sys.executable,
        "-m",
        "src.frequency_analysis",
        "--num_freqs",
        "4",
        "--output_plot",
        str(output_plot),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert output_plot.exists()
    assert output_plot.stat().st_size > 0


def test_compute_frequencies_fft_unscaled():
    torch.manual_seed(0)
    mock_images = torch.rand(3, 100, 100, 3)
    freqs = compute_scene_frequencies(mock_images, num_freqs=10, method="fft_unscaled")
    assert freqs.shape == (10,)
    assert (freqs >= 1.0).all()
    assert freqs.max() <= 75.0
    assert (torch.diff(freqs) >= 0).all()


def test_low_pass_filter_attenuates_high_freq():
    torch.manual_seed(1)
    imgs = torch.rand(2, 64, 64, 3)
    filtered = low_pass_filter(imgs, sigma=5.0)
    assert filtered.shape == imgs.shape
    _, raw_prof = compute_radial_frequencies(imgs)
    _, filt_prof = compute_radial_frequencies(filtered)
    assert filt_prof[-1] < raw_prof[-1]
