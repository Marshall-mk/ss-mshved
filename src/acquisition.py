"""Differentiable MRI acquisition model used by SSL training.

The slice profile is integrated with a quadrature rule (Gauss-Hermite for the gaussian
profile, Gauss-Legendre for boxcar), which reproduces the profile's moments exactly
for the node count used.

By default the target grid's own PSF is subtracted (Cardoso et al., 2015):
``Sigma_delta = max(Sigma_acq - Sigma_target, 0)``, exact per axis because the target
grid is isotropic. Set ``subtract_target_psf`` false in the metadata to disable it.

The quadrature rule is adapted from hydra-inr/src/psf.py.
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import warnings

import numpy as np
import torch
import torch.nn.functional as F

# FWHM -> standard deviation for a Gaussian
_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def _psf_nodes(profile: str, count: int, fwhm: float):
    """1-D quadrature offsets (mm) and weights summing to 1, for ONE PSF axis.

    ``count <= 1`` or ``fwhm <= 0`` collapses to a single node at zero offset, i.e.
    point sampling along this axis.
    """
    if count <= 1 or fwhm <= 0:
        return [0.0], [1.0]
    if profile == "gaussian":
        sigma = fwhm * _FWHM_TO_SIGMA
        x, w = np.polynomial.hermite.hermgauss(int(count))
        return (math.sqrt(2.0) * sigma * x).tolist(), (w / math.sqrt(math.pi)).tolist()
    if profile == "boxcar":
        x, w = np.polynomial.legendre.leggauss(int(count))
        return (0.5 * fwhm * x).tolist(), (w / 2.0).tolist()
    raise ValueError(f"unknown PSF profile '{profile}'")


def _target_fwhm(metadata: Dict) -> float:
    """Nominal FWHM (mm) of the target grid: its voxel size, per Cardoso et al."""
    affine = np.asarray(metadata["target_affine"], dtype=np.float64)
    zooms = np.linalg.norm(affine[:3, :3], axis=0)
    if zooms.max() / max(zooms.min(), 1e-9) > 1.05:
        raise ValueError(
            f"target grid is anisotropic (zooms {np.round(zooms, 3).tolist()}); the "
            f"residual-PSF subtraction is only exact for an isotropic target. Build the "
            f"target grid with native._isotropic_target, or set "
            f"metadata['subtract_target_psf'] = False.")
    return float(zooms.mean())


def _quadrature(metadata: Dict, device, dtype):
    spacing = torch.as_tensor(metadata["acquisition_spacing"], device=device, dtype=dtype)
    if "axes" not in metadata:
        # The stack's voxel-axis directions are required to orient the PSF.
        raise KeyError("metadata['axes'] is required: the unit world directions of the "
                       "stack's three voxel axes, as columns")
    axes = torch.as_tensor(metadata["axes"], device=device, dtype=dtype)
    counts = metadata.get("psf_samples", 3)
    in_plane = metadata.get("psf_in_plane_samples", 1)
    slice_axis = int(torch.argmax(spacing).item())
    anisotropy = float((spacing.max() / spacing.min().clamp_min(1e-6)).item())
    has_slice = anisotropy >= float(metadata.get("min_anisotropy", 1.5))
    widths = spacing.clone()
    widths *= float(metadata.get("in_plane_fwhm_factor", 1.0))
    if has_slice:
        widths[slice_axis] = spacing[slice_axis] * float(metadata.get("fwhm_factor", 1.0))

    if metadata.get("subtract_target_psf", True):
        # Remove the target grid's own PSF so it is not counted twice. This is only
        # defined PER AXIS where the acquisition is COARSER than the target voxel:
        # widths**2 - r0**2 is negative otherwise, and clamping it to zero silently
        # turns a mis-specified forward model into "apply no blur". Clamping is still
        # the right numeric choice -- a coarse reconstruction cannot be un-blurred --
        # but the condition is recorded and warned about rather than absorbed.
        r0 = _target_fwhm(metadata)
        # Strict `<` fires on a grid that MATCHES the acquisition, because
        # widths**2 - r0**2 lands a few ULP below zero. Only a genuinely coarser
        # target is a problem, so compare with a tolerance relative to r0**2.
        invalid = (widths ** 2) < (r0 ** 2) * (1.0 - 1e-6)
        if bool(invalid.any()):
            axes_bad = [i for i in range(3) if bool(invalid[i])]
            metadata["psf_clamped_axes"] = axes_bad
            if not metadata.get("_psf_clamp_warned"):
                metadata["_psf_clamp_warned"] = True
                detail = ", ".join(
                    f"axis {i}: acquisition {float(widths[i]):.3f} mm < target {r0:.3f} mm"
                    for i in axes_bad)
                warnings.warn(
                    f"subtract_target_psf: the target grid is coarser than the "
                    f"acquisition on {len(axes_bad)} axis/axes ({detail}). The residual "
                    f"PSF is undefined there and is clamped to zero, so the projection "
                    f"is SMOOTHER than the acquired stack and metrics computed against "
                    f"it carry a ceiling below 1. Reconstruct at or below the "
                    f"acquisition spacing, or pass "
                    f"metadata['subtract_target_psf']='auto' to acknowledge it.",
                    stacklevel=3)
        else:
            metadata["psf_clamped_axes"] = []
        widths = torch.sqrt(torch.clamp(widths ** 2 - r0 ** 2, min=0.0))

    node_counts = [in_plane, in_plane, in_plane]
    if has_slice:
        node_counts[slice_axis] = counts

    node_lists = [_psf_nodes(metadata.get("psf_profile", "gaussian"), node_counts[i], float(widths[i]))
                  for i in range(3)]
    offsets, weights = [], []
    for i, wi in enumerate(node_lists[0][0]):
        for j, wj in enumerate(node_lists[1][0]):
            for k, wk in enumerate(node_lists[2][0]):
                local = torch.tensor([wi, wj, wk], device=device, dtype=dtype)
                offsets.append(axes @ local)
                weights.append(node_lists[0][1][i] * node_lists[1][1][j] * node_lists[2][1][k])
    return torch.stack(offsets), torch.as_tensor(weights, device=device, dtype=dtype)


def simulate_acquisition(pred_hr: torch.Tensor, metadata: Dict, orientation: int = 0,
                         out_affine: Optional[Sequence] = None,
                         out_shape: Optional[Sequence[int]] = None,
                         return_valid: bool = False):
    """Project an HR prediction through one stack's differentiable PSF.

    By default the result is on the same grid as ``pred_hr``. Passing ``out_affine`` /
    ``out_shape`` projects into that geometry instead, e.g. the stack's native affine and
    shape, to compare against the acquired samples. With ``return_valid`` the second
    return value marks output voxels whose centre falls inside ``pred_hr``.

    Always computed and returned in float32 with autocast disabled.
    """
    with torch.autocast(device_type=pred_hr.device.type, enabled=False):
        return _simulate_acquisition(pred_hr.float(), metadata, out_affine, out_shape,
                                     return_valid)


def _simulate_acquisition(pred_hr, metadata, out_affine, out_shape, return_valid):
    """Float32 implementation of ``simulate_acquisition``."""
    if pred_hr.dim() != 5:
        raise ValueError("pred_hr must have shape (B, C, D, H, W)")
    device, dtype = pred_hr.device, pred_hr.dtype
    target_affine = torch.as_tensor(metadata["target_affine"], device=device, dtype=dtype)
    src_shape = pred_hr.shape[2:]

    if out_affine is None:
        out_affine_t, shape = target_affine, tuple(int(v) for v in src_shape)
    else:
        out_affine_t = torch.as_tensor(out_affine, device=device, dtype=dtype)
        if out_shape is None:
            raise ValueError("out_shape is required when out_affine is given")
        shape = tuple(int(v) for v in out_shape)

    d, h, w = [torch.arange(n, device=device, dtype=dtype) for n in shape]
    gd, gh, gw = torch.meshgrid(d, h, w, indexing="ij")
    index = torch.stack([gd, gh, gw, torch.ones_like(gd)], dim=-1).reshape(-1, 4)
    world = (out_affine_t @ index.t()).t()[:, :3]
    inv_target = torch.linalg.inv(target_affine)
    offsets, weights = _quadrature(metadata, device, dtype)

    def to_grid(points):
        src = (inv_target @ torch.cat([points, torch.ones_like(points[:, :1])], dim=1).t()).t()[:, :3]
        nw = 2.0 * src[:, 2] / max(src_shape[2] - 1, 1) - 1.0
        nh = 2.0 * src[:, 1] / max(src_shape[1] - 1, 1) - 1.0
        nd = 2.0 * src[:, 0] / max(src_shape[0] - 1, 1) - 1.0
        return torch.stack([nw, nh, nd], dim=-1).reshape(1, *shape, 3)

    output = pred_hr.new_zeros((pred_hr.shape[0], pred_hr.shape[1], *shape))
    for offset, weight in zip(offsets, weights):
        grid = to_grid(world + offset)
        sampled = F.grid_sample(pred_hr, grid.expand(pred_hr.shape[0], -1, -1, -1, -1),
                                mode="bilinear", padding_mode="border", align_corners=True)
        output = output + sampled * weight
    if not return_valid:
        return output
    centre = to_grid(world)                       # un-offset voxel centres
    valid = (centre.abs() <= 1.0).all(dim=-1).unsqueeze(1)      # (1, 1, D, H, W)
    return output, valid.expand(pred_hr.shape[0], 1, *shape)
