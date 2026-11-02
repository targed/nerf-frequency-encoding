"""Positional encoding modules for neural radiance fields."""

import math
from typing import Optional
import torch
import torch.nn as nn


class PositionalEncoder(nn.Module):
    """Maps continuous coordinates into a higher-dimensional space using sinusoidal features.

    Supports both canonical dyadic frequency bands (2^k) and arbitrary custom frequency tensors.
    """

    def __init__(
        self,
        num_freqs: int = 10,
        freq_bands: Optional[torch.Tensor] = None,
        include_input: bool = True,
        log_sampling: bool = True,
        input_dim: int = 3,
    ) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.input_dim = input_dim

        if freq_bands is not None:
            if freq_bands.ndim != 1 or freq_bands.shape[0] != num_freqs:
                raise ValueError(
                    f"freq_bands must be 1D tensor with length {num_freqs}, got shape {freq_bands.shape}"
                )
            if (freq_bands <= 0).any():
                raise ValueError("All elements in freq_bands must be strictly positive")
            self.register_buffer("freq_bands", freq_bands.float())
        else:
            if log_sampling:
                bands = 2.0 ** torch.linspace(0.0, num_freqs - 1, steps=num_freqs)
            else:
                bands = torch.linspace(1.0, 2.0 ** (num_freqs - 1), steps=num_freqs)
            self.register_buffer("freq_bands", bands.float())

        self.out_dim = (self.input_dim if include_input else 0) + self.input_dim * 2 * num_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes coordinates.

        Args:
            x: Tensor of shape (..., input_dim)

        Returns:
            Tensor of shape (..., out_dim)
        """
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input with last dimension {self.input_dim}, got {x.shape[-1]}"
            )

        out = [x] if self.include_input else []
        for freq in self.freq_bands:
            out.append(torch.sin(x * (freq * math.pi)))
            out.append(torch.cos(x * (freq * math.pi)))
        return torch.cat(out, dim=-1)
