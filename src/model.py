"""Neural Radiance Field (NeRF) MLP architecture."""

from typing import List, Optional, Tuple
import torch
import torch.nn as nn


class NeRF(nn.Module):
    """Neural Radiance Field MLP predicting volume density and directional color.

    Architecture:
    - 8-layer MLP processing 3D coordinates with a skip connection at layer 4 (by default).
    - Density (alpha) is predicted from coordinate features independent of viewing direction.
    - View direction is concatenated with coordinate feature representation to predict RGB color,
      enforcing multiview consistency with directional radiance effects.
    """

    def __init__(
        self,
        d_input: int = 63,
        d_dir: int = 27,
        net_depth: int = 8,
        net_width: int = 256,
        skips: Optional[List[int]] = None,
    ) -> None:
        """Initializes the NeRF MLP.

        Args:
            d_input: Dimension of encoded 3D position vector.
            d_dir: Dimension of encoded viewing direction vector.
            net_depth: Number of layers in coordinate MLP backbone.
            net_width: Number of hidden units per linear layer.
            skips: Layer indices after which coordinate skip connection is concatenated.
        """
        super().__init__()
        self.d_input = d_input
        self.d_dir = d_dir
        self.net_depth = net_depth
        self.net_width = net_width
        self.skips = list(skips) if skips is not None else [4]

        # Coordinate processing layers
        self.pts_linears = nn.ModuleList(
            [nn.Linear(d_input, net_width)]
            + [
                nn.Linear(net_width + d_input, net_width)
                if i in self.skips
                else nn.Linear(net_width, net_width)
                for i in range(net_depth - 1)
            ]
        )

        # Direction and output heads
        self.views_linears = nn.ModuleList(
            [nn.Linear(d_dir + net_width, net_width // 2)]
        )
        self.feature_linear = nn.Linear(net_width, net_width)
        self.alpha_linear = nn.Linear(net_width, 1)
        self.rgb_linear = nn.Linear(net_width // 2, 3)

    def forward(
        self, x: torch.Tensor, d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through NeRF network.

        Args:
            x: Encoded 3D coordinates tensor of shape (..., d_input).
            d: Encoded viewing directions tensor of shape (..., d_dir).
               If d has fewer dimensions than x (e.g. per-ray directions with
               per-sample points), it is broadcast to match x's leading dimensions.

        Returns:
            rgb: Predicted RGB color tensor of shape (..., 3) bounded in [0, 1].
            alpha: Predicted raw volume density tensor of shape (..., 1).
        """
        # Coordinate MLP backbone
        h = x
        for i, layer in enumerate(self.pts_linears):
            h = layer(h)
            h = torch.relu(h)
            if i in self.skips:
                h = torch.cat([x, h], dim=-1)

        alpha = self.alpha_linear(h)
        feature = self.feature_linear(h)

        # Broadcast viewing directions if necessary
        if d.ndim < feature.ndim:
            diff_dims = feature.ndim - d.ndim
            for _ in range(diff_dims):
                d = d.unsqueeze(-2)
            d = d.expand(*feature.shape[:-1], d.shape[-1])

        h = torch.cat([feature, d], dim=-1)

        # Viewing direction MLP head
        for layer in self.views_linears:
            h = layer(h)
            h = torch.relu(h)

        rgb = torch.sigmoid(self.rgb_linear(h))
        return rgb, alpha
