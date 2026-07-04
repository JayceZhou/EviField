"""Utilities for converting LTEM domain colors to and from 2D vector fields."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor


EPS = 1e-6


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _rgb_to_hsv(image: Tensor) -> Tensor:
    _require(image.ndim == 3 and image.shape[0] == 3, f"Expected RGB image [3, H, W], got {tuple(image.shape)}.")
    image = image.float().clamp(0.0, 1.0)
    r, g, b = image[0], image[1], image[2]
    maxc, _ = image.max(dim=0)
    minc, _ = image.min(dim=0)
    delta = maxc - minc

    hue = torch.zeros_like(maxc)
    valid = delta > EPS

    r_mask = valid & (maxc == r)
    g_mask = valid & (maxc == g)
    b_mask = valid & (maxc == b)

    hue[r_mask] = torch.remainder((g[r_mask] - b[r_mask]) / delta[r_mask], 6.0)
    hue[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
    hue[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
    hue = torch.remainder(hue / 6.0, 1.0)

    saturation = torch.zeros_like(maxc)
    nonzero_value = maxc > EPS
    saturation[nonzero_value] = delta[nonzero_value] / maxc[nonzero_value]
    value = maxc
    return torch.stack([hue, saturation, value], dim=0)


def _hsv_to_rgb(image: Tensor) -> Tensor:
    _require(image.ndim == 3 and image.shape[0] == 3, f"Expected HSV image [3, H, W], got {tuple(image.shape)}.")
    h, s, v = image[0].float(), image[1].float().clamp(0.0, 1.0), image[2].float().clamp(0.0, 1.0)
    h = torch.remainder(h, 1.0) * 6.0
    c = v * s
    x = c * (1.0 - torch.abs(torch.remainder(h, 2.0) - 1.0))
    m = v - c

    zeros = torch.zeros_like(h)
    rp = torch.zeros_like(h)
    gp = torch.zeros_like(h)
    bp = torch.zeros_like(h)

    region0 = (0.0 <= h) & (h < 1.0)
    region1 = (1.0 <= h) & (h < 2.0)
    region2 = (2.0 <= h) & (h < 3.0)
    region3 = (3.0 <= h) & (h < 4.0)
    region4 = (4.0 <= h) & (h < 5.0)
    region5 = (5.0 <= h) & (h <= 6.0)

    rp[region0], gp[region0], bp[region0] = c[region0], x[region0], zeros[region0]
    rp[region1], gp[region1], bp[region1] = x[region1], c[region1], zeros[region1]
    rp[region2], gp[region2], bp[region2] = zeros[region2], c[region2], x[region2]
    rp[region3], gp[region3], bp[region3] = zeros[region3], x[region3], c[region3]
    rp[region4], gp[region4], bp[region4] = x[region4], zeros[region4], c[region4]
    rp[region5], gp[region5], bp[region5] = c[region5], zeros[region5], x[region5]

    return torch.stack([rp + m, gp + m, bp + m], dim=0).clamp(0.0, 1.0)


def domain_color_to_vector_field(
    image: Tensor,
    saturation_threshold: float = 0.05,
    value_threshold: float = 0.05,
) -> Tuple[Tensor, Tensor]:
    """Map an LTEM domain color image to a unit 2D vector field.

    Mapping rule:
    - Hue encodes vector direction on the image x/y plane.
    - Valid colorful pixels are mapped to unit vectors [cos(theta), sin(theta)].
    - Low-saturation or near-black pixels are treated as invalid/background.
    """
    hsv = _rgb_to_hsv(image)
    hue, saturation, value = hsv[0], hsv[1], hsv[2]
    valid = ((saturation >= saturation_threshold) & (value >= value_threshold)).float().unsqueeze(0)
    angle = hue * (2.0 * math.pi)
    field = torch.stack([torch.cos(angle), torch.sin(angle)], dim=0)
    field = field * valid
    return field, valid


def vector_field_to_domain_color(
    field: Tensor,
    valid_mask: Optional[Tensor] = None,
) -> Tensor:
    """Render a 2D vector field back to a canonical LTEM domain color image.

    Inverse mapping rule:
    - Vector angle maps back to hue.
    - Valid pixels are rendered with full saturation/value for a clear domain map.
    - Invalid pixels are rendered as black.
    """
    _require(field.ndim == 3 and field.shape[0] == 2, f"Expected vector field [2, H, W], got {tuple(field.shape)}.")
    x = field[0].float()
    y = field[1].float()
    angle = torch.atan2(y, x)
    hue = torch.remainder(angle / (2.0 * math.pi), 1.0)
    if valid_mask is None:
        valid = (torch.linalg.norm(field.float(), dim=0, keepdim=True) > EPS).float()
    else:
        _require(valid_mask.ndim == 3 and valid_mask.shape[0] == 1, f"Expected valid_mask [1, H, W], got {tuple(valid_mask.shape)}.")
        valid = (valid_mask > 0.5).float()
    saturation = valid.squeeze(0)
    value = valid.squeeze(0)
    return _hsv_to_rgb(torch.stack([hue, saturation, value], dim=0))
