"""Simple native-stack training loop for the three MSHVED training modes."""

import contextlib
import math
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from .data import HRLRDataGenerator, create_dataset
from .losses import MSHVEDLoss, ReconstructionLoss
from .native import SubjectDataset, native_collate, ssl_step
from .mshved import create_mshved
from .utils import find_latest_checkpoint, save_model_checkpoint


def _cycle(loader):
    while True:
        for batch in loader:
            yield batch


# Orientation subsets evaluated on labelled validation data. Real clinical inference
# may only have two stacks, so each two-view combination is reported separately.
VAL_COMBOS = {
    "acs": (True, True, True),
    "ac": (True, True, False),
    "as": (True, False, True),
    "cs": (False, True, True),
}


def _panel(volume):
    """Three orthogonal mid-slices of a (D, H, W) tensor, tiled side by side."""
    volume = volume.detach().float().cpu()
    d, h, w = volume.shape
    planes = [volume[d // 2], volume[:, h // 2], volume[:, :, w // 2]]
    rows = max(p.shape[0] for p in planes)
    cols = max(p.shape[1] for p in planes)
    out = []
    for plane in planes:
        canvas = torch.zeros(rows, cols)
        canvas[:plane.shape[0], :plane.shape[1]] = plane
        out.append(canvas)
    return torch.cat(out, dim=1)


def _sample_panel(inputs, mask, sr):
    """Input (mean of available stacks) above the reconstruction, mid-slices across."""
    available = [v[0, 0] for i, v in enumerate(inputs) if mask[0, i]]
    reference = torch.stack(available).mean(0) if available else torch.zeros_like(sr[0, 0])
    image = torch.cat([_panel(reference), _panel(sr[0, 0])], dim=0)
    lo, hi = float(image.min()), float(image.max())
    image = (image - lo) / max(hi - lo, 1e-6)
    return (image * 255).round().clamp(0, 255).to(torch.uint8).numpy()


def _git_state():
    """Commit hash and whether the working tree had uncommitted changes."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": dirty}


def _ssl_rampup(mode, step, steps_per_epoch, rampup_epochs):
    """Ramp-up weight for the unsupervised term, exp(-5 (1 - t)^2).

    Schedule from Laine & Aila (Temporal Ensembling, ICLR 2017) and Tarvainen & Valpola
    (Mean Teacher, NeurIPS 2017). Applied only in semi-supervised mode.
    """
    if mode != "semi_supervised" or rampup_epochs <= 0:
        return 1.0
    t = min(step / max(rampup_epochs * steps_per_epoch, 1), 1.0)
    return float(torch.exp(torch.tensor(-5.0 * (1.0 - t) ** 2)))


def evaluate_synthetic_val(model, loader, device):
    """HR reconstruction L1 per orientation subset, on simulated LR/HR pairs.

    Same VAL_COMBOS as the subject-folder path, so the two report comparable keys,
    but the batch layout differs (tuples from create_dataset, not native_collate
    dicts) so it cannot share that loop.
    """
    model.eval()
    sums, counts = {}, {}
    with torch.no_grad():
        for stacks, target, _, _, mask, fov in loader:
            orientations = [v.to(device).float() for v in stacks]
            fov_masks = [v.to(device).float() for v in fov]
            target = target.to(device).float()
            available = mask.to(device)
            for name, combo in VAL_COMBOS.items():
                wanted = torch.tensor(combo, device=device)
                usable = (available | ~wanted).all(dim=1)
                if not bool(usable.any()):
                    continue
                outputs = model(orientations, orientation_mask=available & wanted,
                                fov_masks=fov_masks)
                value = float(torch.nn.functional.l1_loss(
                    outputs["sr_output"][usable], target[usable]))
                key = f"hr_{name}"
                sums[key] = sums.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1
    return {k: sums[k] / counts[k] for k in sums}


def evaluate_subject_model(model, loader, device, acquisition_loss, mode,
                           enable_1to1_ssl,
                           lambda_2to1=1.0, lambda_1to1=0.0, lambda_dc=0.0,
                           kl_weight=0.1, lambda_ei=0.0, ei_max_degrees=15.0, log_images=0):
    """Validation metrics.

    Labelled subjects give HR reconstruction L1 per orientation subset (keys ``hr_<combo>``),
    each restricted to the subjects that actually have those orientations. Unlabelled
    subjects give the acquisition-space SSL objective (key ``ssl``) -- that is a
    held-out LR prediction error, NOT an HR reconstruction metric.
    """
    model.eval()
    sums = {}
    counts = {}
    panels = []

    def add(key, value):
        sums[key] = sums.get(key, 0.0) + float(value)
        counts[key] = counts.get(key, 0) + 1

    with torch.no_grad():
        for batch in loader:
            batch = {k: ([v.to(device) for v in value] if k in {"orientations", "fov_masks"}
                         else value.to(device) if torch.is_tensor(value) else value)
                     for k, value in batch.items()}
            labelled = batch["has_target"].to(device)
            available = batch["orientation_mask"].to(device)

            if labelled.any():
                for name, combo in VAL_COMBOS.items():
                    wanted = torch.tensor(combo, device=device)
                    # only subjects that have every orientation this combo asks for
                    usable = labelled & (available | ~wanted).all(dim=1)
                    if not bool(usable.any()):
                        continue
                    mask = available & wanted
                    outputs = model(batch["orientations"], orientation_mask=mask,
                                    fov_masks=batch["fov_masks"])
                    add(f"hr_{name}", torch.nn.functional.l1_loss(
                        outputs["sr_output"][usable], batch["target"][usable]))

            if len(panels) < log_images:
                # Full-orientation forward, as at inference.
                outputs = model(batch["orientations"], orientation_mask=available,
                                fov_masks=batch["fov_masks"])
                panels.append((batch["case"][0],
                               _sample_panel(batch["orientations"], available,
                                             outputs["sr_output"])))

            if not bool(labelled.all()):
                # Same loss weights as training, evaluated over every held-out combination.
                parts = ssl_step(model, batch, acquisition_loss, lambda_2to1=lambda_2to1,
                                 lambda_1to1=lambda_1to1, lambda_dc=lambda_dc,
                                 all_combinations=True,
                                 enable_1to1=enable_1to1_ssl, kl_weight=kl_weight,
                                 lambda_ei=lambda_ei, ei_max_degrees=ei_max_degrees)
                add("ssl", parts["total"])

    return {key: sums[key] / counts[key] for key in sums}, panels


def train_subject_model(
    mode, labelled_dir, model_dir, val_dir=None, unlabelled_dir=None,
    output_shape=(128, 128, 128), spacing=1.0, jitter_mm=0.0,
    epochs=100, batch_size=1, learning_rate=1e-4,
    device="cuda", num_workers=0, checkpoint=None, num_scales=4, init_filters=32,
    blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), final_activation="clamp",
    decoder_upsample_mode="trilinear", recon_loss_type="charbonnier",
    lambda_sup=1.0, lambda_2to1=1.0, lambda_1to1=0.0, lambda_dc=0.0,
    enable_1to1_ssl=False, ssl_all_combinations=False, kl_weight=0.1, kl_anneal_epochs=10,
    lambda_ei=0.0, ei_max_degrees=15.0,
    reconstruct_orientations=False, save_interval=10,
    mixed_precision="no", max_grad_norm=1.0, warmup_ratio=0.05,
    use_wandb=False, wandb_project="mshved", wandb_entity=None, wandb_run_name=None,
    log_images=0, image_interval=10, cli_args=None,
    use_fov_masks=True, fov_attenuation=1.0, smooth_fov=True, fov_transition_width=3.0,
    recon_weight=1.0, use_ssim=False, ssim_weight=0.0, use_perceptual=False,
    perceptual_weight=0.0, perceptual_network="alex", is_fake_3d=False,
    orientation_weight=0.0, balanced_orientation_combos=False,
    ssl_rampup_epochs=0, ssl_every=1, init_weights=None, coarsen_ssl_targets=False,
    labelled_image_paths=None, labelled_val_image_paths=None,
    generator_kwargs=None, use_cache=False,
):
    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

    # Labelled data comes in one of two shapes, and they are not interchangeable:
    #   * subject folders holding registered stacks plus hr.nii.gz -> SubjectDataset;
    #   * a list of isotropic HR volumes (e.g. the KCH csv) -> the synthetic pipeline,
    #     which simulates the orthogonal LR stacks from each HR volume on the fly.
    # Semi-supervised training usually wants the second: real HR targets exist as
    # whole volumes, not as pre-registered clinical stacks, while the unlabelled side
    # stays native. Passing labelled_image_paths selects it.
    synthetic_labelled = labelled_image_paths is not None
    if synthetic_labelled:
        generator = HRLRDataGenerator(output_shape=list(output_shape),
                                      **(generator_kwargs or {}))
        # Resample HR onto atlas_res, which the generator assumes.
        target_spacing = (generator_kwargs or {}).get("atlas_res", [1.0, 1.0, 1.0])
        labelled = create_dataset(image_paths=labelled_image_paths, generator=generator,
                                  target_shape=list(output_shape), use_cache=use_cache,
                                  target_spacing=target_spacing,
                                  return_resolution=True, is_training=True,
                                  balanced_orientation_combos=balanced_orientation_combos)
        labelled_loader = DataLoader(labelled, batch_size=batch_size, shuffle=True,
                                     num_workers=num_workers,
                                     persistent_workers=num_workers > 0)
    elif mode in {"supervised", "semi_supervised"}:
        labelled = SubjectDataset(labelled_dir, output_shape, require_hr=True,
                                  spacing=spacing, jitter_mm=jitter_mm)
        labelled_loader = DataLoader(labelled, batch_size=batch_size, shuffle=True,
                                     num_workers=num_workers, collate_fn=native_collate,
                                     persistent_workers=num_workers > 0)
    else:
        # Self-supervised training draws only from the unlabelled loader.
        labelled = labelled_loader = None
    unlabelled_loader = None
    if mode in {"self_supervised", "semi_supervised"}:
        ssl_target_mm = spacing if coarsen_ssl_targets else None
        unlabelled = SubjectDataset(unlabelled_dir, output_shape, require_hr=False,
                                    spacing=spacing, jitter_mm=jitter_mm,
                                    ssl_target_mm=ssl_target_mm)
        unlabelled_loader = DataLoader(unlabelled, batch_size=batch_size, shuffle=True,
                                       num_workers=num_workers, collate_fn=native_collate,
                                       persistent_workers=num_workers > 0)

    model = create_mshved(
        config="default", num_orientations=3, in_channels=1, out_channels=1,
        num_scales=num_scales, init_filters=init_filters,
        blocks_down=tuple(blocks_down), blocks_up=tuple(blocks_up),
        reconstruct_orientations=reconstruct_orientations,
        final_activation=final_activation, upsample_mode=decoder_upsample_mode,
        use_fov_masks=use_fov_masks, fov_attenuation=fov_attenuation,
        smooth_fov=smooth_fov, fov_transition_width=fov_transition_width,
    ).to(device)
    model_config_args = {"final_activation": final_activation, "use_fov_masks": use_fov_masks,
                         "fov_attenuation": fov_attenuation, "smooth_fov": smooth_fov,
                         "fov_transition_width": fov_transition_width,
                         "init_filters": init_filters, "num_scales": num_scales}
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    supervised_loss = MSHVEDLoss(recon_loss_type=recon_loss_type, recon_weight=recon_weight,
                                 kl_weight=kl_weight, kl_annealing=False,
                                 use_perceptual=use_perceptual,
                                 perceptual_weight=perceptual_weight,
                                 perceptual_network=perceptual_network, is_fake_3d=is_fake_3d,
                                 use_ssim=use_ssim, ssim_weight=ssim_weight,
                                 orientation_weight=orientation_weight).to(device)
    acquisition_loss = ReconstructionLoss(recon_loss_type)
    os.makedirs(model_dir, exist_ok=True)

    # Resume from the latest checkpoint in model_dir if none is given.
    if checkpoint is None:
        checkpoint = find_latest_checkpoint(model_dir)
        if checkpoint:
            print(f"Auto-detected checkpoint: {checkpoint}", flush=True)

    state = None
    start_epoch = 0
    resume_step = 0
    if checkpoint:
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = state.get("epoch", -1) + 1
        resume_step = state.get("global_step", 0) or 0
        print(f"Resuming from epoch {start_epoch}", flush=True)
    elif init_weights:
        # Fine-tuning: weights only. Optimiser, schedule and epoch count start afresh.
        init = torch.load(init_weights, map_location=device)
        model.load_state_dict(init["model_state_dict"])
        source = init.get("model_config") or {}
        for key in ("final_activation", "use_fov_masks", "fov_attenuation", "smooth_fov",
                    "fov_transition_width", "init_filters", "num_scales"):
            if key in source and source[key] != model_config_args.get(key):
                print(f"WARNING: init_weights {key}={source[key]!r}, this run uses "
                      f"{model_config_args.get(key)!r}", flush=True)
        print(f"Initialised weights from {init_weights}", flush=True)
        del init

    val_loader = None
    if val_dir:
        # No jitter for validation, so the metric is comparable across epochs.
        val_dataset = SubjectDataset(val_dir, output_shape, require_hr=(mode == "supervised"),
                                     spacing=spacing,
                                     ssl_target_mm=spacing if coarsen_ssl_targets else None)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, collate_fn=native_collate,
                                persistent_workers=num_workers > 0)

    labelled_val_loader = None
    if synthetic_labelled and labelled_val_image_paths:
        labelled_val_loader = DataLoader(
            create_dataset(image_paths=labelled_val_image_paths, generator=generator,
                           target_spacing=(generator_kwargs or {}).get("atlas_res",
                                                                       [1.0, 1.0, 1.0]),
                           target_shape=list(output_shape), use_cache=use_cache,
                           return_resolution=True, is_training=False),
            batch_size=batch_size, shuffle=False, num_workers=num_workers,
            persistent_workers=num_workers > 0)

    labelled_iter = _cycle(labelled_loader)
    unlabelled_iter = _cycle(unlabelled_loader) if unlabelled_loader is not None else None
    steps = max(len(labelled_loader) if mode != "self_supervised" else 0,
                len(unlabelled_loader) if unlabelled_loader is not None else 0)

    total_steps = max(steps * epochs, 1)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps)
    if state is not None and "scheduler_state_dict" in state:
        scheduler.load_state_dict(state["scheduler_state_dict"])

    # fp16 needs a loss scaler; bf16 does not.
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mixed_precision)
    scaler = torch.amp.GradScaler(device.type, enabled=(mixed_precision == "fp16"))

    def autocast():
        if amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=amp_dtype)

    model_config = {
        "num_orientations": 3, "num_scales": num_scales, "init_filters": init_filters,
        "blocks_down": list(blocks_down), "blocks_up": list(blocks_up),
        "reconstruct_orientations": reconstruct_orientations,
        "decoder_upsample_mode": decoder_upsample_mode,
        "final_activation": final_activation,
        # Saved so inference rebuilds the fusion exactly as trained.
        "use_fov_masks": use_fov_masks, "fov_attenuation": fov_attenuation,
        "smooth_fov": smooth_fov, "fov_transition_width": fov_transition_width,
    }
    # Shared by training_config.json, the wandb config and every checkpoint;
    # records the effective values, defaults included.
    training_config = {
        "mode": mode,
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio, "max_grad_norm": max_grad_norm,
        "mixed_precision": mixed_precision, "device": str(device),
        "output_shape": list(output_shape), "spacing": spacing, "jitter_mm": jitter_mm,
        "recon_loss_type": recon_loss_type,
        "lambda_sup": lambda_sup, "lambda_2to1": lambda_2to1,
        "lambda_1to1": lambda_1to1, "lambda_dc": lambda_dc, "kl_weight": kl_weight,
        "kl_anneal_epochs": kl_anneal_epochs,
        "enable_1to1_ssl": enable_1to1_ssl, "ssl_all_combinations": ssl_all_combinations,
        "lambda_ei": lambda_ei, "ei_max_degrees": ei_max_degrees,
        "ssl_rampup_epochs": ssl_rampup_epochs, "ssl_every": ssl_every,
        "init_weights": str(init_weights) if init_weights else None,
        "coarsen_ssl_targets": coarsen_ssl_targets,
        "recon_weight": recon_weight, "use_ssim": use_ssim, "ssim_weight": ssim_weight,
        "use_perceptual": use_perceptual, "perceptual_weight": perceptual_weight,
        "perceptual_network": perceptual_network, "is_fake_3d": is_fake_3d,
        "orientation_weight": orientation_weight,
        "balanced_orientation_combos": balanced_orientation_combos,
        "labelled_dir": str(labelled_dir) if labelled_dir else None,
        "unlabelled_dir": str(unlabelled_dir) if unlabelled_dir else None,
        "val_dir": str(val_dir) if val_dir else None,
        "labelled_source": "synthetic_hr_volumes" if synthetic_labelled else "subject_folders",
        "n_labelled": len(labelled) if labelled is not None else 0,
        "n_unlabelled": len(unlabelled_loader.dataset) if unlabelled_loader else 0,
        "n_val": len(val_loader.dataset) if val_loader else 0,
        "n_labelled_val": len(labelled_val_image_paths or []),
        "steps_per_epoch": steps, "total_steps": total_steps,
        "resumed_from": str(checkpoint) if checkpoint else None,
        "start_epoch": start_epoch,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "started": datetime.now().isoformat(timespec="seconds"),
        "n_labelled_synthetic_val": len(labelled_val_loader.dataset) if labelled_val_loader else 0,
        # Every parsed CLI argument, verbatim.
        "cli": cli_args,
        "command": " ".join(sys.argv),
        **_git_state(),
    }
    with open(os.path.join(model_dir, "training_config.json"), "w") as handle:
        # default=str serialises non-JSON values such as Path.
        json.dump({"model": model_config, "training": training_config}, handle, indent=2,
                  default=str)
    print(f"Training configuration saved to: "
          f"{os.path.join(model_dir, 'training_config.json')}", flush=True)

    run = None
    if use_wandb:
        import wandb
        run = wandb.init(project=wandb_project, entity=wandb_entity, name=wandb_run_name,
                         resume="allow" if checkpoint else False,
                         config={**training_config, **model_config})
    # Selection metric: HR reconstruction where labels exist, otherwise the
    # acquisition-space SSL objective.
    best_val = float("inf")
    if state is not None and state.get("val_loss") is not None:
        best_val = state["val_loss"]
        print(f"Best validation from checkpoint: {best_val:.6f}", flush=True)

    # SSMSHVED_PROFILE_STEPS=N: time each phase of a step (GPU-synchronised) for N
    # steps after a 3-step warm-up, print the breakdown and stop.
    profile_steps = int(os.environ.get("SSMSHVED_PROFILE_STEPS", "0"))
    timings, profiled = defaultdict(float), 0
    clock = [time.perf_counter()]

    def tick(name):
        if profile_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            timings[name] += now - clock[0]
            clock[0] = now

    global_step = resume_step
    for epoch in range(start_epoch, epochs):
        # Reshuffle the balanced orientation-combo schedule each epoch.
        if labelled_loader is not None and hasattr(labelled_loader.dataset, "set_epoch"):
            labelled_loader.dataset.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        epoch_parts = {key: 0.0 for key in
                       ("supervised", "ssl_2to1", "ssl_1to1", "data_consistency", "ei", "kl")}
        for _ in range(steps):
            optimizer.zero_grad()
            pieces = {}
            step_loss = 0.0

            # One KL schedule for both branches: linear warm-up over kl_anneal_epochs
            # (so it scales with the dataset), driven by the global step so it survives
            # a resume. Validation uses the full weight so the selection metric stays
            # comparable across epochs.
            anneal_steps = kl_anneal_epochs * steps
            kl_now = kl_weight * (min(global_step / anneal_steps, 1.0)
                                  if anneal_steps > 0 else 1.0)
            supervised_loss.kl_weight = kl_now

            def backprop(value, phase="ssl"):
                # Backward runs outside autocast. Called once per forward (see ssl_step);
                # gradients accumulate across calls.
                tick(f"{phase}_forward")
                with torch.autocast(device_type=device.type, enabled=False):
                    scaler.scale(value).backward()
                tick(f"{phase}_backward")

            tick("logging/other")

            with autocast():
                if mode in {"supervised", "semi_supervised"}:
                    batch = next(labelled_iter)
                    if synthetic_labelled:
                        # create_dataset(return_resolution=True) yields
                        # (lr_stacks, hr, resolutions, thicknesses, mask, fov_masks)
                        stacks, target, _, _, mask, fov = batch
                        orientations = [v.to(device).float() for v in stacks]
                        mask = mask.to(device)
                        fov_masks = [v.to(device).float() for v in fov]
                        target = target.to(device).float()
                    else:
                        orientations = [v.to(device).float() for v in batch["orientations"]]
                        mask = batch["orientation_mask"].to(device)
                        fov_masks = [v.to(device).float() for v in batch["fov_masks"]]
                        target = batch["target"].to(device).float()
                    tick("labelled_data")
                    outputs = model(orientations, orientation_mask=mask,
                                    fov_masks=fov_masks)
                    # The supervised loss runs in float32 with autocast disabled; SSIM
                    # and the perceptual network are not accurate in bf16.
                    with torch.autocast(device_type=device.type, enabled=False):
                        sup = supervised_loss(outputs["sr_output"].float(), target,
                                              [(mu.float(), lv.float())
                                               for mu, lv in outputs["posteriors"]],
                                              orientation_outputs=None,
                                              return_components=True)
                    # Backprop now so the supervised graph is freed before the SSL forwards.
                    backprop(lambda_sup * sup["total"], phase="supervised")
                    step_loss += float(lambda_sup * sup["total"].detach())
                    pieces["supervised"] = sup["total"].detach()
                    for part in ("reconstruction", "ssim", "perceptual", "kl"):
                        if part in sup:
                            pieces[f"sup_{part}"] = sup[part].detach()
                    del outputs, sup, orientations, fov_masks, target
                # semi-supervised: the SSL term on every ssl_every-th step only, so the
                # small unlabelled set is not cycled once per labelled batch
                if mode == "self_supervised" or (mode == "semi_supervised"
                                                 and global_step % ssl_every == 0):
                    batch = next(unlabelled_iter)
                    batch = {k: ([v.to(device) for v in value] if k in {"orientations", "fov_masks"}
                                 else value.to(device) if torch.is_tensor(value) else value)
                             for k, value in batch.items()}
                    tick("unlabelled_data")
                    ssl = ssl_step(model, batch, acquisition_loss, lambda_2to1=lambda_2to1,
                                   lambda_1to1=lambda_1to1, lambda_dc=lambda_dc,
                                   all_combinations=ssl_all_combinations,
                                   enable_1to1=enable_1to1_ssl, kl_weight=kl_now,
                                   lambda_ei=lambda_ei, ei_max_degrees=ei_max_degrees,
                                   backward=backprop,
                                   scale=_ssl_rampup(mode, global_step, steps,
                                                     ssl_rampup_epochs))
                    pieces.update(ssl)
                    step_loss += float(ssl["total"])
                    del batch
                    tick("ssl_forward")
            if not math.isfinite(step_loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            if max_grad_norm > 0:
                # unscale first, otherwise the clip threshold is applied to scaled grads
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            tick("optimizer")
            if profile_steps:
                profiled += 1
                if profiled == 3:
                    timings.clear()
                elif profiled == profile_steps + 3:
                    total = sum(timings.values())
                    print(f"\nProfile over {profile_steps} steps "
                          f"({total / profile_steps:.2f} s/step):", flush=True)
                    for name, seconds in sorted(timings.items(), key=lambda kv: -kv[1]):
                        print(f"  {name:<18} {seconds / profile_steps:7.3f} s/step "
                              f"{100 * seconds / total:5.1f}%", flush=True)
                    if device.type == "cuda":
                        print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                              flush=True)
                    return model
            if run is not None and global_step % 20 == 0:
                run.log({"train/step_loss": step_loss,
                         "train/learning_rate": scheduler.get_last_lr()[0],
                         **{f"train/{k}": float(v) for k, v in pieces.items()
                            if torch.is_tensor(v)}}, step=global_step)
            epoch_loss += step_loss
            for key in epoch_parts:
                if key in pieces:
                    epoch_parts[key] += float(pieces[key])
        divisor = max(steps, 1)
        message = f"Epoch {epoch + 1}/{epochs}: loss={epoch_loss / divisor:.6f}"
        if mode in {"self_supervised", "semi_supervised"}:
            message += (f" ssl_2to1={epoch_parts['ssl_2to1'] / divisor:.6f}"
                        f" ssl_1to1={epoch_parts['ssl_1to1'] / divisor:.6f}"
                        f" dc={epoch_parts['data_consistency'] / divisor:.6f}")
            if lambda_ei > 0:
                message += f" ei={epoch_parts['ei'] / divisor:.6f}"
        val_metrics, val_panels = {}, []
        if labelled_val_loader is not None:
            val_metrics.update(evaluate_synthetic_val(model, labelled_val_loader, device))
        if val_loader is not None:
            ssl_metrics, val_panels = evaluate_subject_model(
                model, val_loader, device, acquisition_loss, mode,
                enable_1to1_ssl,
                lambda_2to1=lambda_2to1, lambda_1to1=lambda_1to1,
                lambda_dc=lambda_dc, kl_weight=kl_weight,
                lambda_ei=lambda_ei, ei_max_degrees=ei_max_degrees,
                log_images=(log_images if run is not None
                            and (epoch + 1) % image_interval == 0 else 0))
            val_metrics.update(ssl_metrics)
            for key in sorted(val_metrics):
                # hr_* are HR reconstruction L1; ssl is an acquisition-space loss
                message += f" val_{key}={val_metrics[key]:.6f}"
        message += f" lr={scheduler.get_last_lr()[0]:.2e}"
        print(message, flush=True)
        if run is not None:
            run.log({"epoch": epoch + 1, "train/loss": epoch_loss / divisor,
                     "train/learning_rate": scheduler.get_last_lr()[0],
                     **{f"train/{k}": v / divisor for k, v in epoch_parts.items()},
                     **{f"val/{k}": v for k, v in val_metrics.items()},
                     **({"val/samples": [wandb.Image(p, caption=f"{c} (top: input mean, "
                                                                f"bottom: reconstruction)")
                                         for c, p in val_panels]} if val_panels else {})},
                    step=global_step)
        # "hr_acs" when labels exist, otherwise the acquisition-space "ssl" objective.
        selection = val_metrics.get("hr_acs", val_metrics.get("ssl"))

        def _save(path, val):
            save_model_checkpoint(
                path, model, optimizer, epoch, epoch_loss / max(steps, 1),
                val_loss=val, scheduler_state_dict=scheduler.state_dict(),
                model_config=model_config, training_config=training_config,
                val_metrics=val_metrics or None, global_step=global_step)

        if selection is not None and selection < best_val:
            best_val = selection
            _save(os.path.join(model_dir, "mshved_native_best.pth"), best_val)
            print(f"  saved best (val={best_val:.6f})", flush=True)

        # Checkpoint every epoch so a killed job loses at most one epoch. Only every
        # `save_interval`-th checkpoint is kept; the previous one is removed once the
        # new one is in place. Writing to a temporary file and renaming it means a kill
        # mid-save never leaves a truncated checkpoint for auto-resume to pick up.
        path = os.path.join(model_dir, f"checkpoint_epoch_{epoch + 1}.pth")
        _save(path + ".tmp", selection)
        os.replace(path + ".tmp", path)
        if epoch % save_interval != 0:
            previous = os.path.join(model_dir, f"checkpoint_epoch_{epoch}.pth")
            if os.path.exists(previous):
                os.remove(previous)
    if run is not None:
        run.finish()
    return model

