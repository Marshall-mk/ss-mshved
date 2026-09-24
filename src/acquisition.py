"""Small differentiable MRI acquisition wrapper used by SSL training.

The quadrature rule is adapted from hydra-inr/src/psf.py.  MSHVED keeps the
wrapper local so the training code does not depend on Hydra's dataset/model.

Two things here are worth reading before changing them.

**The rule is a quadrature rule, not a sampling of the profile.** Gauss-Hermite for
the gaussian profile, Gauss-Legendre for boxcar. Both reproduce the profile's moments
exactly for the node count used, which a normalised point sampling of the profile does
not: nodes on ``linspace(-2, 2)`` weighted by ``exp(-x^2/2)`` recover only 85% of
sigma^2 at three nodes, and converge to a truncated integral rather than to the right
answer as the count grows; equally-weighted nodes at +-fwhm/2 give twice the correct
boxcar variance. Getting this wrong mis-states the slice thickness the model is asked
to invert, which is the one quantity the PSF exists to represent.

**The target grid's own PSF is subtracted by default.** ``pred_hr`` is a discretised
volume, so it already carries the PSF of its own grid; blurring it by the full acquired
profile counts that twice. Cardoso et al. (2015) give the residual as
``Sigma_delta = max(Sigma_acq - Sigma_target, 0)``, and because the target grid is
isotropic (``native.py`` builds it that way) ``Sigma_target`` is a multiple of the
identity, so the subtraction is exact per axis in the stack's own frame regardless of
its rotation. Set ``subtract_target_psf`` false in the metadata to recover the previous
behaviour.
"""

import math
from typing import Dict, Optional, Sequence, Tuple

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
        # Silently assuming world axes mis-orients the PSF of any oblique stack, so
        # require the caller to pass the stack's voxel-axis directions explicitly.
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
        r0 = _target_fwhm(metadata)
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

    By default the result is on the same grid as ``pred_hr`` (the registered common
    grid), which is what the earlier interface returned.

    Passing ``out_affine`` / ``out_shape`` instead projects into that geometry -- pass
    the stack's *native* affine and shape to compare against the acquired samples
    rather than against an interpolation of them. That is the meaningful comparison:
    resampling the measurement onto the common grid first adds interpolation structure
    at the slice pitch which no reconstruction can reproduce, so the loss would be
    partly a fit to the interpolator.

    With ``return_valid`` the second return value marks output voxels whose centre
    falls inside ``pred_hr``; outside it ``grid_sample`` extends the border and the
    values are meaningless. Native stacks routinely extend beyond the reconstructed
    volume, so the loss must be restricted to that mask.
    """
    del orientation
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
