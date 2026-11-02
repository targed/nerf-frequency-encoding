import pytest
import torch
from src.encoding import PositionalEncoder


def test_dyadic_encoding_dimensions():
    encoder = PositionalEncoder(num_freqs=10, include_input=True, log_sampling=True)
    assert encoder.out_dim == 3 + 3 * 2 * 10  # 63 channels for 3D coordinates
    x = torch.randn(32, 3)
    encoded = encoder(x)
    assert encoded.shape == (32, 63)
    # Check that first 3 features are original identity coordinates
    assert torch.allclose(encoded[:, :3], x)


def test_custom_frequency_dimensions():
    custom_freqs = torch.tensor([1.2, 3.4, 7.8, 12.1])
    encoder = PositionalEncoder(num_freqs=4, freq_bands=custom_freqs, include_input=True)
    assert encoder.out_dim == 3 + 3 * 2 * 4  # 27 channels
    x = torch.randn(16, 3)
    encoded = encoder(x)
    assert encoded.shape == (16, 27)


def test_encoder_gradient_flow():
    encoder = PositionalEncoder(num_freqs=4, include_input=True)
    x = torch.randn(8, 3, requires_grad=True)
    encoded = encoder(x)
    loss = encoded.sum()
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_invalid_frequencies_rejected():
    with pytest.raises(ValueError):
        # Mismatched length
        PositionalEncoder(num_freqs=4, freq_bands=torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError):
        # Non-positive frequency
        PositionalEncoder(num_freqs=2, freq_bands=torch.tensor([-1.0, 2.0]))


def test_without_input_coordinates():
    encoder = PositionalEncoder(num_freqs=5, include_input=False)
    assert encoder.out_dim == 3 * 2 * 5  # 30 channels
    x = torch.randn(10, 3)
    encoded = encoder(x)
    assert encoded.shape == (10, 30)


def test_multidimensional_batch_shape():
    encoder = PositionalEncoder(num_freqs=4, include_input=True)
    x = torch.randn(2, 8, 16, 3)
    encoded = encoder(x)
    assert encoded.shape == (2, 8, 16, encoder.out_dim)


def test_linear_sampling():
    encoder = PositionalEncoder(num_freqs=4, log_sampling=False)
    expected_bands = torch.linspace(1.0, 2.0 ** 3, steps=4)
    assert torch.allclose(encoder.freq_bands, expected_bands)


def test_input_dimension_mismatch():
    encoder = PositionalEncoder(num_freqs=4, input_dim=3)
    x = torch.randn(8, 2)
    with pytest.raises(ValueError, match="Expected input with last dimension 3"):
        encoder(x)


def test_custom_input_dim():
    encoder = PositionalEncoder(num_freqs=3, input_dim=2, include_input=True)
    assert encoder.out_dim == 2 + 2 * 2 * 3  # 14
    x = torch.randn(5, 2)
    encoded = encoder(x)
    assert encoded.shape == (5, 14)


def test_device_transfer():
    device = torch.device("cpu")
    encoder = PositionalEncoder(num_freqs=4).to(device)
    x = torch.randn(10, 3, device=device)
    encoded = encoder(x)
    assert encoded.device == device
    assert encoder.freq_bands.device == device



