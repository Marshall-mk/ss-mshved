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


ORIENTATIONS = ("axial", "coronal", "sagittal")


def discover_subject_dirs(root: str) -> List[str]:
    root = Path(root)
    return sorted(str(p) for p in root.iterdir() if p.is_dir())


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

    The reference stack's own affine must NOT be used as the reconstruction grid. It is
    anisotropic for any clinical stack, so the "isotropic super-resolution" output would
    inherit 5 mm voxels along one axis; and ``affine_resample_3d`` anchors the target
    grid at voxel index 0, so a 128^3 window taken from a stack affine starts in a
    corner of the head rather than covering it. Building the grid explicitly fixes both,
    and removes the dependence on which orientation happens to be discovered first.

    ``jitter_mm`` offsets the grid centre by up to that many mm along each world axis,
    resampled per call. Without it the window never moves, so a 128 mm box on a 250 mm
    stack shows the model the same central region every epoch and never the periphery --
    while inference (infer.py) slides a window over the whole volume. This is the native
    analogue of the RandSpatialCropd the synthetic pipeline already applies. Moving the
    grid is safe here because the forward model projects into each stack's own native
    geometry via its real affine, and ``return_valid`` masks whatever the prediction
    does not cover. Keep it at 0 for validation so the metric stays comparable.
    """
    ref_affine = np.asarray(reference.affine, dtype=np.float64)
    centre = nib.affines.apply_affine(
        ref_affine, (np.asarray(reference.shape[:3], dtype=np.float64) - 1.0) / 2.0)
    if jitter_mm > 0:
        # torch's RNG, not numpy's: DataLoader reseeds torch per worker but leaves
        # numpy's state inherited from the fork, so every worker would otherwise
        # draw the same offset and the jitter would be per-batch, not per-sample.
        draw = (torch.rand(3, dtype=torch.float64) * 2.0 - 1.0).numpy() * jitter_mm
        centre = centre + draw
    shape = np.asarray(output_shape, dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.diag([spacing] * 3)
    affine[:3, 3] = centre - affine[:3, :3] @ ((shape - 1.0) / 2.0)
    return affine.astype(np.float32)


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
        # native geometry, so the SSL loss can be taken against the acquired samples
        # instead of against an interpolation of them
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
                 spacing: float = 1.0, jitter_mm: float = 0.0):
        self.cases = discover_subject_dirs(root)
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
        # The HR affine is reused as the reconstruction grid only when it already *is*
        # the grid we want: isotropic (the residual-PSF subtraction in acquisition.py is
        # exact only then) and the right shape (affine_resample_3d anchors at voxel index
        # 0, so a smaller window cut from a bigger HR grid starts in a corner of the head).
        # Otherwise build the grid explicitly, exactly as for unlabelled subjects.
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
            # one decode per stack: `value` is resampled onto the common grid in place,
            # `raw` is kept as the native-geometry SSL target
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
            metadata.append(_metadata(path, target_affine,
                                      acquisition.get(path.stem, acquisition.get(orientation))))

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

    ``native_space`` compares against the acquired samples in the stack's own geometry.
    The alternative -- projecting onto the common grid and comparing with the resampled
    stack -- makes the target an interpolation of the measurement, whose structure at
    the slice pitch no reconstruction can reproduce, so part of the loss is a fit to the
    interpolator rather than to the data.
    """
    meta = batch["metadata"][b][index]
    if not native_space:
        predicted = simulate_acquisition(model_output, meta, index)
        return predicted, batch["orientations"][index][b:b + 1], None
    target = batch["native"][b][index]
    if target is None:
        return None, None, None
    target = target.unsqueeze(0).to(model_output.device, model_output.dtype)
    predicted, valid = simulate_acquisition(
        model_output, meta, index,
        out_affine=batch["native_affine"][b][index],
        out_shape=batch["native_shape"][b][index], return_valid=True)
    return predicted, target, valid


def _acquisition_loss(loss_fn, predicted, target, valid):
    """Loss over the voxels the prediction actually covers.

    A native stack routinely extends well beyond the reconstructed volume; outside it
    ``grid_sample`` extends the border, so those voxels carry no information and must
    not enter the mean. Zero-filling instead of masking would dilute the loss by the
    out-of-bounds fraction, which varies per stack.
    """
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
    """Rotate a volume about its centre, returning it with a validity mask.

    Two things here are easy to get wrong.

    **The rotation has to be conjugated by the patch aspect ratio.** ``affine_grid``
    works in normalised coordinates where every axis spans [-1, 1], so on a
    128x128x64 patch a plain rotation matrix applied there is a shear in physical
    space, not a rotation -- it would stretch anatomy along the short axis and the
    "equivariance" being enforced would be to the wrong group. Conjugating by
    diag(extent/2) makes it a true rigid rotation for isotropic voxels.

    **The mask is not optional.** Corners rotate out of the volume and ``grid_sample``
    fills them with zeros; scoring the EI loss there teaches the network to paint
    zero borders. The threshold keeps only voxels interpolated entirely from inside,
    which also erodes the one-voxel boundary where interpolation mixes in the fill.
    """
    shape = volume.shape[2:]
    device, dtype = volume.device, volume.dtype
    rotation = _random_rotation(max_degrees, device, torch.float32)

    # grid_sample's last axis is ordered (W, H, D), the reverse of the tensor's
    # (D, H, W), so the matrix is flipped on both axes to match.
    rotation = rotation.flip(0).flip(1)
    extent = torch.tensor([shape[2], shape[1], shape[0]], device=device, dtype=torch.float32)
    matrix = torch.diag(2.0 / extent) @ rotation @ torch.diag(extent / 2.0)

    theta = torch.zeros(1, 3, 4, device=device, dtype=torch.float32)
    theta[0, :3, :3] = matrix
    grid = F.affine_grid(theta, (1, 1, *shape), align_corners=False)
    grid = grid.to(dtype).expand(volume.shape[0], -1, -1, -1, -1)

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
             native_space=True, lambda_ei=0.0, ei_max_degrees=15.0):
    """Compute acquisition-space SSL losses for one native batch."""
    zero = batch["orientations"][0].new_zeros(())
    parts = {"ssl_2to1": zero.clone(), "ssl_1to1": zero.clone(),
             "data_consistency": zero.clone(), "kl": zero.clone(),
             "ei": zero.clone()}
    count = 0
    dc_count = 0
    ei_count = 0
    for b in range(batch["orientation_mask"].shape[0]):
        available = torch.nonzero(batch["orientation_mask"][b], as_tuple=False).flatten().tolist()
        if len(available) < 2:
            continue
        # One random held-out orientation per iteration, so over training every
        # orientation gets held out; `available[-1]` always held out sagittal.
        if all_combinations:
            held_out = available
        else:
            held_out = [available[int(torch.randint(len(available), (1,)).item())]]
        for held in held_out:
            if len(available) >= 3:
                held = int(held)
                source_mask = torch.tensor([[i in available and i != held for i in range(3)]], device=batch["orientation_mask"].device)
                inputs = [v[b:b + 1] for v in batch["orientations"]]
                outputs = model(inputs, orientation_mask=source_mask,
                                fov_masks=[v[b:b + 1] for v in batch["fov_masks"]])
                predicted, target, valid = _project(outputs["sr_output"], batch, b, held, native_space)
                if predicted is None:
                    continue
                parts["ssl_2to1"] = parts["ssl_2to1"] + _acquisition_loss(loss_fn, predicted, target, valid)
                parts["kl"] = parts["kl"] + model_kl(outputs)
                count += 1
        if enable_1to1 and len(available) == 2:
            for source, held in ((available[0], available[1]), (available[1], available[0])):
                source_mask = torch.tensor([[i == source for i in range(3)]], device=batch["orientation_mask"].device)
                inputs = [v[b:b + 1] for v in batch["orientations"]]
                outputs = model(inputs, orientation_mask=source_mask,
                                fov_masks=[v[b:b + 1] for v in batch["fov_masks"]])
                # `held` is the orientation being predicted, not `source`; the previous
                # version reused a stale `held` from the 2->1 loop above.
                predicted, target, valid = _project(outputs["sr_output"], batch, b, int(held), native_space)
                if predicted is None:
                    continue
                parts["ssl_1to1"] = parts["ssl_1to1"] + _acquisition_loss(loss_fn, predicted, target, valid)
                parts["kl"] = parts["kl"] + model_kl(outputs)
                count += 1
        if lambda_dc > 0 or lambda_ei > 0:
            full_mask = batch["orientation_mask"][b:b + 1]
            sample_fov = [v[b:b + 1] for v in batch["fov_masks"]]
            outputs = model([v[b:b + 1] for v in batch["orientations"]], orientation_mask=full_mask,
                            fov_masks=sample_fov)

        if lambda_ei > 0:
            # Equivariant Imaging (Chen et al., ICCV 2021). Measurement consistency
            # says nothing about the nullspace of A -- for thick-slice stacks that is
            # most of the through-plane detail. Rotating the ANATOMY while holding the
            # acquisition operator fixed moves that nullspace relative to the tissue,
            # so requiring R(A(Tx)) = Tx constrains directions no stack ever observed.
            # The operator must not be rotated with the object: doing both is a change
            # of coordinates and teaches nothing.
            rotated, valid_g = transform_volume(outputs["sr_output"], ei_max_degrees)
            virtual = []
            for i in range(3):
                if i in available:
                    virtual.append(simulate_acquisition(rotated, batch["metadata"][b][i], i))
                else:
                    virtual.append(torch.zeros_like(rotated))
            regenerated = model(virtual, orientation_mask=full_mask, fov_masks=sample_fov)
            parts["ei"] = parts["ei"] + _masked_loss(
                loss_fn, regenerated["sr_output"], rotated, valid_g)
            ei_count += 1

        if lambda_dc > 0:
            for i in available:
                projected, target, valid = _project(outputs["sr_output"], batch, b, int(i), native_space)
                if projected is None:
                    continue
                parts["data_consistency"] = parts["data_consistency"] + _acquisition_loss(
                    loss_fn, projected, target, valid)
                dc_count += 1
    denom = max(count, 1)
    for key in ("ssl_2to1", "ssl_1to1", "kl"):
        parts[key] = parts[key] / denom
    # data consistency accumulates once per available orientation, so it has its own
    # divisor; sharing `count` scaled it with the number of stacks per subject.
    parts["data_consistency"] = parts["data_consistency"] / max(dc_count, 1)
    parts["ei"] = parts["ei"] / max(ei_count, 1)
    total = (lambda_2to1 * parts["ssl_2to1"] + lambda_1to1 * parts["ssl_1to1"]
             + lambda_dc * parts["data_consistency"] + lambda_ei * parts["ei"]
             + kl_weight * parts["kl"])
    parts["total"] = total
    return parts


def model_kl(outputs):
    value = outputs["sr_output"].new_zeros(())
    for mu, logvar in outputs["posteriors"]:
        value = value + 0.5 * (mu.square() + logvar.exp() - logvar - 1).mean()
    return value

