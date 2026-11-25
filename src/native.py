"""Native registered-stack dataset and the small native training loop helpers."""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .acquisition import simulate_acquisition
from .data import affine_resample_3d, resample_with_fov_mask
from .losses import KLDivergence


ORIENTATIONS = ("axial", "coronal", "sagittal")


def discover_subject_dirs(root) -> List[str]:
    """Subject folders under ``root``, or under each of several roots (a list)."""
    roots = [root] if isinstance(root, (str, Path)) else list(root)
    return sorted(str(p) for r in roots for p in Path(r).iterdir() if p.is_dir())


def _find_file(case: Path, stem: str, suffixes):
    for suffix in suffixes:
        path = case / f"{stem}{suffix}"
        if path.is_file():
            return path
    return None


def _crop_pad(volume: torch.Tensor, shape):
    result = torch.zeros((volume.shape[0], *shape), dtype=volume.dtype)
    source_slices, target_slices = [], []
    for old, new in zip(volume.shape[1:], shape):
        count = min(old, new)
        source_slices.append(slice((old - count) // 2, (old - count) // 2 + count))
        target_slices.append(slice((new - count) // 2, (new - count) // 2 + count))
    result[(slice(None), *target_slices)] = volume[(slice(None), *source_slices)]
    return result


def _isotropic_target(reference: "nib.Nifti1Image", output_shape, spacing: float = 1.0,
                      jitter_mm: float = 0.0):
    """An isotropic RAS grid of ``output_shape``, centred on the reference volume.

    ``jitter_mm`` offsets the centre by a random amount of up to that many mm per world
    axis on each call; keep it at 0 for validation.
    """
    ref_affine = np.asarray(reference.affine, dtype=np.float64)
    centre = nib.affines.apply_affine(
        ref_affine, (np.asarray(reference.shape[:3], dtype=np.float64) - 1.0) / 2.0)
    if jitter_mm > 0:
        draw = (torch.rand(3, dtype=torch.float64) * 2.0 - 1.0).numpy() * jitter_mm
        centre = centre + draw
    shape = np.asarray(output_shape, dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.diag([spacing] * 3)
    affine[:3, 3] = centre - affine[:3, :3] @ ((shape - 1.0) / 2.0)
    return affine.astype(np.float32)


def coarsen_stack(image: "nib.Nifti1Image", min_mm: float) -> "nib.Nifti1Image":
    """``image`` resampled so no axis is finer than ``min_mm``; coarser axes are kept.

    A reconstruction on a ``min_mm`` grid cannot hold finer detail, so an SSL target
    finer than that is unreachable and the forward model's residual-PSF subtraction
    clamps to zero on those axes. The field of view is kept (the first voxel centre
    moves by half the change in voxel size) and the stack is Gaussian-filtered first so
    the coarser grid does not alias -- the same as utils/acquisition_metrics.py
    --inplane_mm, but applied to every axis so near-isotropic 3D stacks are covered too.
    """
    from nibabel import processing as nibproc
    from scipy.ndimage import gaussian_filter
    zooms = np.asarray(image.header.get_zooms()[:3], float)
    new = np.maximum(zooms, float(min_mm))
    if np.allclose(new, zooms):
        return image
    ratio = new / zooms
    shape = np.maximum(np.round(np.asarray(image.shape[:3]) / ratio), 1).astype(int)
    affine = np.asarray(image.affine, float).copy()
    affine[:3, 3] = affine[:3, :3] @ ((ratio - 1) / 2) + affine[:3, 3]
    affine[:3, :3] = affine[:3, :3] * ratio[None, :]
    sigma = np.sqrt(np.maximum(ratio ** 2 - 1, 0)) / 2.3548
    data = gaussian_filter(np.asarray(image.get_fdata(), np.float32), sigma)
    out = nibproc.resample_from_to(nib.Nifti1Image(data, image.affine),
                                   (tuple(int(v) for v in shape), affine), order=1, cval=0.0)
    return nib.Nifti1Image(np.asarray(out.dataobj, np.float32), affine)


def _is_reusable_grid(image: "nib.Nifti1Image", output_shape, tol: float = 1.05) -> bool:
    """True if ``image``'s own grid can serve as the reconstruction target grid."""
    zooms = np.linalg.norm(np.asarray(image.affine, dtype=np.float64)[:3, :3], axis=0)
    isotropic = zooms.max() / max(zooms.min(), 1e-9) <= tol
    return isotropic and tuple(int(v) for v in image.shape[:3]) == tuple(output_shape)


def _metadata(path: Path, target_affine, acquisition=None):
    image = nib.load(str(path))
    affine = np.asarray(image.affine, dtype=np.float32)
    zooms = np.asarray(image.header.get_zooms()[:3], dtype=np.float32)
    spacing = np.asarray((acquisition or {}).get("acquisition_spacing", zooms), dtype=np.float32)
    axes = affine[:3, :3] / np.maximum(zooms, 1e-6)[None, :]
    return {
        "source_affine": affine.tolist(),
        # native geometry of the acquired stack, used as the SSL target
        "source_shape": [int(v) for v in image.shape[:3]],
        "target_affine": np.asarray(target_affine, dtype=np.float32).tolist(),
        "acquisition_spacing": spacing.tolist(),
        "axes": axes.tolist(),
        "psf_samples": 3,
        "psf_in_plane_samples": 1,
        "fwhm_factor": 1.0,
        "in_plane_fwhm_factor": 1.0,
    }


class SubjectDataset(Dataset):
    """Registered single-contrast subjects with optional ``hr.nii.gz`` targets."""

    def __init__(self, root: str, output_shape=(128, 128, 128), require_hr=False,
                 spacing: float = 1.0, jitter_mm: float = 0.0, ssl_target_mm=None):
        self.cases = discover_subject_dirs(root)
        # if set, the native SSL targets are coarsened to no finer than this (mm)
        self.ssl_target_mm = ssl_target_mm
        self.output_shape = tuple(int(v) for v in output_shape)
        self.require_hr = require_hr
        self.spacing = float(spacing)
        self.jitter_mm = float(jitter_mm)
        if not self.cases:
            raise ValueError(f"No subject directories found in {root}")
        for case_name in self.cases:
            case = Path(case_name)
            present = [_find_file(case, o, (".nii.gz", "_upsampled.nii.gz")) for o in ORIENTATIONS]
            if not any(present):
                raise ValueError(f"No orientation stacks found in {case}")
            if require_hr and not _find_file(case, "hr", (".nii.gz",)):
                raise ValueError(f"Labelled subject has no hr.nii.gz: {case}")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        case = Path(self.cases[index])
        paths = [_find_file(case, o, (".nii.gz", "_upsampled.nii.gz")) for o in ORIENTATIONS]
        hr_path = _find_file(case, "hr", (".nii.gz",))
        reference = hr_path or next(p for p in paths if p is not None)
        ref_img = nib.load(str(reference))
        # Reuse the HR grid only if it is isotropic and already the target shape.
        target_affine = _isotropic_target(ref_img, self.output_shape, self.spacing,
                                          jitter_mm=self.jitter_mm)
        if hr_path is not None and _is_reusable_grid(ref_img, self.output_shape):
            target_affine = np.asarray(ref_img.affine, dtype=np.float32)

        acquisition = {}
        acq_file = case / "acquisition.json"
        if acq_file.is_file():
            with open(acq_file) as f:
                acquisition = json.load(f)

        arrays, metadata, masks = [], [], []
        native, native_affine, native_shape = [], [], []
        all_values = []
        for orientation, path in zip(ORIENTATIONS, paths):
            if path is None:
                arrays.append(torch.zeros(1, *self.output_shape))
                metadata.append({"target_affine": target_affine.tolist(),
                                 "acquisition_spacing": [1, 1, 1], "axes": np.eye(3).tolist(),
                                 "source_shape": list(self.output_shape)})
                masks.append(torch.ones(1, *self.output_shape))
                native.append(None); native_affine.append(None); native_shape.append(None)
                continue
            image = nib.load(str(path))
            # `value` is resampled onto the common grid; `raw` is the native-geometry SSL target
            raw = torch.from_numpy(np.asarray(image.get_fdata(), dtype=np.float32)).unsqueeze(0)
            value = raw.clone()
            source_affine = torch.as_tensor(image.affine, dtype=torch.float32)
            target_affine_t = torch.as_tensor(target_affine, dtype=torch.float32)
            value, fov = resample_with_fov_mask(value, source_affine, target_affine_t,
                                                self.output_shape)
            mask_path = _find_file(case, orientation, ("_fov_mask.nii.gz", "_mask.nii.gz"))
            if mask_path is not None:
                mask_img = nib.load(str(mask_path))
                mask = torch.from_numpy(np.asarray(mask_img.get_fdata(), dtype=np.float32)).unsqueeze(0)
                mask = affine_resample_3d(mask, torch.as_tensor(mask_img.affine, dtype=torch.float32),
                                          target_affine_t, self.output_shape, mode="nearest")
                fov = 1.0 - mask.clamp(0, 1)
            arrays.append(value)
            masks.append(fov.clamp(0, 1))
            native.append(raw)
            native_affine.append(source_affine)
            native_shape.append([int(v) for v in image.shape[:3]])
            all_values.append(value[fov < 0.5].flatten())
            meta = _metadata(path, target_affine,
                             acquisition.get(path.stem, acquisition.get(orientation)))
            if self.ssl_target_mm:
                coarse = coarsen_stack(image, self.ssl_target_mm)
                if coarse is not image:
                    native[-1] = torch.from_numpy(np.asarray(coarse.dataobj, np.float32)).unsqueeze(0)
                    native_affine[-1] = torch.as_tensor(coarse.affine, dtype=torch.float32)
                    native_shape[-1] = [int(v) for v in coarse.shape[:3]]
                    # the filtered target's resolution is the coarser spacing, which is
                    # also what the forward model must blur to
                    meta["acquisition_spacing"] = np.maximum(
                        meta["acquisition_spacing"], self.ssl_target_mm).tolist()
                    meta["source_affine"] = np.asarray(coarse.affine, np.float32).tolist()
                    meta["source_shape"] = native_shape[-1]
            metadata.append(meta)

        finite = torch.cat([v for v in all_values if v.numel()])
        low, high = torch.quantile(finite, torch.tensor([0.005, 0.995])).tolist()
        scale = max(high - low, 1e-6)
        arrays = [((v - low) / scale).clamp(0, 1) for v in arrays]
        # the native stacks are the SSL targets, so they must carry the same scaling
        native = [None if v is None else ((v - low) / scale).clamp(0, 1) for v in native]
        target = None
        if hr_path is not None:
            image = nib.load(str(hr_path))
            target = affine_resample_3d(torch.from_numpy(np.asarray(image.get_fdata(), dtype=np.float32)).unsqueeze(0),
                                        torch.as_tensor(image.affine, dtype=torch.float32),
                                        torch.as_tensor(target_affine, dtype=torch.float32), self.output_shape)
            target = ((target - low) / scale).clamp(0, 1)
        return {"orientations": arrays, "orientation_mask": torch.tensor([p is not None for p in paths]),
                "fov_masks": masks, "metadata": metadata, "target": target,
                "native": native, "native_affine": native_affine, "native_shape": native_shape,
                "has_target": target is not None, "case": str(case)}


def native_collate(batch):
    return {
        "orientations": [torch.stack([sample["orientations"][i] for sample in batch]) for i in range(3)],
        "orientation_mask": torch.stack([sample["orientation_mask"] for sample in batch]),
        "fov_masks": [torch.stack([sample["fov_masks"][i] for sample in batch]) for i in range(3)],
        "metadata": [sample["metadata"] for sample in batch],
        # native stacks differ in shape between subjects and orientations, so they stay
        # a list of lists rather than a stacked tensor
        "native": [sample["native"] for sample in batch],
        "native_affine": [sample["native_affine"] for sample in batch],
        "native_shape": [sample["native_shape"] for sample in batch],
        "target": None if not any(s["has_target"] for s in batch) else torch.stack(
            [s["target"] if s["target"] is not None else torch.zeros_like(batch[0]["orientations"][0]) for s in batch]),
        "has_target": torch.tensor([s["has_target"] for s in batch]),
        "case": [s["case"] for s in batch],
    }


def _project(model_output, batch, b, index, native_space: bool):
    """Forward project one prediction into orientation ``index``.

    With ``native_space`` the prediction is projected into the stack's own acquisition
    geometry and compared with the acquired samples; otherwise it is projected onto the
    common grid and compared with the resampled stack.
    """
    meta = batch["metadata"][b][index]
    if not native_space:
        predicted = simulate_acquisition(model_output, meta, index)
        return predicted, batch["orientations"][index][b:b + 1], None
    target = batch["native"][b][index]
    if target is None:
        return None, None, None
    target = target.unsqueeze(0).to(model_output.device, torch.float32)
    predicted, valid = simulate_acquisition(
        model_output, meta, index,
        out_affine=batch["native_affine"][b][index],
        out_shape=batch["native_shape"][b][index], return_valid=True)
    return predicted, target, valid


def _acquisition_loss(loss_fn, predicted, target, valid):
    """Loss restricted to the voxels the prediction covers (``valid``)."""
    if valid is None:
        return loss_fn(predicted, target)
    m = valid.expand_as(predicted)
    if not bool(m.any()):
        return predicted.sum() * 0.0
    return loss_fn(predicted[m], target[m])


def _random_rotation(max_degrees, device, dtype):
    """A random 3-D rotation matrix, angles uniform in +/- max_degrees per axis."""
    a = (torch.rand(3, device=device, dtype=dtype) * 2.0 - 1.0) * math.radians(max_degrees)
    cx, cy, cz = torch.cos(a)
    sx, sy, sz = torch.sin(a)
    one = torch.ones((), device=device, dtype=dtype)
    zero = torch.zeros((), device=device, dtype=dtype)
    rx = torch.stack([torch.stack([one, zero, zero]),
                      torch.stack([zero, cx, -sx]),
                      torch.stack([zero, sx, cx])])
    ry = torch.stack([torch.stack([cy, zero, sy]),
                      torch.stack([zero, one, zero]),
                      torch.stack([-sy, zero, cy])])
    rz = torch.stack([torch.stack([cz, -sz, zero]),
                      torch.stack([sz, cz, zero]),
                      torch.stack([zero, zero, one])])
    return rz @ ry @ rx


def transform_volume(volume, max_degrees):
    """Rotate a volume about its centre by a random rigid rotation.

    Returns the rotated volume and a mask of voxels sampled entirely from inside the
    original. The rotation is applied in physical space, so it stays rigid on non-cubic
    patches. Computed in float32.
    """
    with torch.autocast(device_type=volume.device.type, enabled=False):
        return _transform_volume(volume.float(), max_degrees)


def _transform_volume(volume, max_degrees):
    shape = volume.shape[2:]
    device = volume.device
    rotation = _random_rotation(max_degrees, device, torch.float32)

    # grid_sample's last axis is ordered (W, H, D), the reverse of the tensor's
    # (D, H, W), so the matrix is flipped on both axes to match.
    rotation = rotation.flip(0).flip(1)
    extent = torch.tensor([shape[2], shape[1], shape[0]], device=device, dtype=torch.float32)
    matrix = torch.diag(2.0 / extent) @ rotation @ torch.diag(extent / 2.0)

    theta = torch.zeros(1, 3, 4, device=device, dtype=torch.float32)
    theta[0, :3, :3] = matrix
    grid = F.affine_grid(theta, (1, 1, *shape), align_corners=False)
    grid = grid.expand(volume.shape[0], -1, -1, -1, -1)

    rotated = F.grid_sample(volume, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)
    ones = torch.ones_like(volume[:, :1])
    support = F.grid_sample(ones, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)
    return rotated, (support > 0.999)


def _masked_loss(loss_fn, prediction, target, valid):
    mask = valid.expand_as(prediction)
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    return loss_fn(prediction[mask], target[mask])


def ssl_step(model, batch, loss_fn, lambda_2to1=1.0, lambda_1to1=0.0, lambda_dc=0.0,
             all_combinations=False, enable_1to1=False, kl_weight=1.0,
             native_space=True, lambda_ei=0.0, ei_max_degrees=15.0,
             backward=None, scale=1.0):
    """Compute acquisition-space SSL losses for one native batch.

    ``backward``: if given, each forward's weighted contribution is backpropagated as soon
    as it is computed, so only one forward graph is held at a time; ``parts`` then holds
    detached values for logging. With ``backward=None``, ``parts["total"]`` is the
    graph-attached loss.

    ``scale`` multiplies every term (the semi-supervised ramp-up).

    The KL term is the same multi-scale KL as the supervised loss (``model_kl``), taken
    on every forward pass that is backpropagated (hold-outs, the full-orientation
    forward, and the EI re-reconstruction) and averaged over them.
    """
    mask_all = batch["orientation_mask"]
    device = mask_all.device
    plans = [torch.nonzero(mask_all[b], as_tuple=False).flatten().tolist()
             for b in range(mask_all.shape[0])]

    # Denominators up front, so contributions can be backpropagated immediately.
    n_2to1 = sum((len(a) if all_combinations else 1) for a in plans if len(a) >= 3)
    n_1to1 = sum(2 for a in plans if enable_1to1 and len(a) == 2)
    count = max(n_2to1 + n_1to1, 1)
    # data consistency is averaged over every (subject, orientation) pair
    dc_count = max(sum(len(a) for a in plans if len(a) >= 2), 1)
    ei_count = max(sum(1 for a in plans if len(a) >= 2), 1)
    # one KL per backpropagated forward
    full_forwards = (sum(1 for a in plans if len(a) >= 2) * (1 + (lambda_ei > 0))
                     if (lambda_dc > 0 or lambda_ei > 0) else 0)
    kl_count = max(n_2to1 + n_1to1 + full_forwards, 1)

    zero = batch["orientations"][0].new_zeros(())
    parts = {k: zero.clone() for k in ("ssl_2to1", "ssl_1to1", "data_consistency", "kl", "ei")}
    graph_total = zero.clone()

    def commit(contribution, logs):
        nonlocal graph_total
        if backward is not None:
            backward(contribution * scale)
        else:
            graph_total = graph_total + contribution
        for key, value in logs.items():
            parts[key] = parts[key] + value.detach()

    for b, available in enumerate(plans):
        if len(available) < 2:
            continue
        sample_fov = [v[b:b + 1] for v in batch["fov_masks"]]
        inputs = [v[b:b + 1] for v in batch["orientations"]]

        # Hold out one random orientation per iteration.
        if len(available) >= 3:
            if all_combinations:
                held_out = available
            else:
                held_out = [available[int(torch.randint(len(available), (1,)).item())]]
            for held in held_out:
                held = int(held)
                source_mask = torch.tensor([[i in available and i != held for i in range(3)]],
                                           device=device)
                outputs = model(inputs, orientation_mask=source_mask, fov_masks=sample_fov)
                predicted, target, valid = _project(outputs["sr_output"], batch, b, held,
                                                    native_space)
                if predicted is None:
                    continue
                loss = _acquisition_loss(loss_fn, predicted, target, valid) / count
                kl = model_kl(outputs) / kl_count
                commit(lambda_2to1 * loss + kl_weight * kl, {"ssl_2to1": loss, "kl": kl})

        if enable_1to1 and len(available) == 2:
            for source, held in ((available[0], available[1]), (available[1], available[0])):
                source_mask = torch.tensor([[i == source for i in range(3)]], device=device)
                outputs = model(inputs, orientation_mask=source_mask, fov_masks=sample_fov)
                # `held` is the orientation being predicted, not `source`.
                predicted, target, valid = _project(outputs["sr_output"], batch, b, int(held),
                                                    native_space)
                if predicted is None:
                    continue
                loss = _acquisition_loss(loss_fn, predicted, target, valid) / count
                kl = model_kl(outputs) / kl_count
                commit(lambda_1to1 * loss + kl_weight * kl, {"ssl_1to1": loss, "kl": kl})

        if lambda_dc > 0 or lambda_ei > 0:
            # DC and EI share this forward (EI's target is its output), so they are
            # committed together.
            full_mask = mask_all[b:b + 1]
            outputs = model(inputs, orientation_mask=full_mask, fov_masks=sample_fov)
            kl = model_kl(outputs) / kl_count
            contribution = kl_weight * kl
            logs = {"kl": kl}

            if lambda_ei > 0:
                # Equivariant Imaging (Chen et al., ICCV 2021): rotate the reconstruction,
                # re-measure it with the fixed acquisition operators, and require the
                # re-reconstruction to match.
                rotated, valid_g = transform_volume(outputs["sr_output"], ei_max_degrees)
                virtual = [simulate_acquisition(rotated, batch["metadata"][b][i], i)
                           if i in available else torch.zeros_like(rotated) for i in range(3)]
                regenerated = model(virtual, orientation_mask=full_mask, fov_masks=sample_fov)
                ei = _masked_loss(loss_fn, regenerated["sr_output"].float(), rotated,
                                  valid_g) / ei_count
                kl_regenerated = model_kl(regenerated) / kl_count
                contribution = contribution + lambda_ei * ei + kl_weight * kl_regenerated
                logs["ei"] = ei
                logs["kl"] = logs["kl"] + kl_regenerated

            if lambda_dc > 0:
                dc = zero.clone()
                for i in available:
                    projected, target, valid = _project(outputs["sr_output"], batch, b, int(i),
                                                        native_space)
                    if projected is None:
                        continue
                    dc = dc + _acquisition_loss(loss_fn, projected, target, valid)
                dc = dc / dc_count
                contribution = contribution + lambda_dc * dc
                logs["data_consistency"] = dc

            commit(contribution, logs)

    detached_total = (lambda_2to1 * parts["ssl_2to1"] + lambda_1to1 * parts["ssl_1to1"]
                      + lambda_dc * parts["data_consistency"] + lambda_ei * parts["ei"]
                      + kl_weight * parts["kl"]) * scale
    parts["total"] = detached_total if backward is not None else graph_total * scale
    return parts


_KL = KLDivergence()


def model_kl(outputs):
    """Multi-scale KL of one forward pass: the same term as the supervised loss
    (``MSHVEDLoss``), each scale weighted by its spatial size relative to the largest."""
    if not outputs["posteriors"]:
        return outputs["sr_output"].new_zeros((), dtype=torch.float32)
    return _KL.multi_scale(outputs["posteriors"], use_volume_heuristic=True)

