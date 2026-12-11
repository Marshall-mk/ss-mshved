# Multi-Stack Reconstruction of Brain MRI through Physics-Guided Semi-Supervision

Our model reconstructs an isotropic high-resolution brain MRI from up to three orthogonal low-resolution stacks (axial, coronal, sagittal). It extends [MS-HVED]( https://github.com/cai4cai/ms-hved): the stacks still fuse through a Product-of-Gaussians (PoG) posterior in a multi-scale latent space, and in addition the model learns from **real clinical stacks that have no high-resolution reference**.

Training combines two sources of data:
- **Supervised:** simulated stacks with an HR target.
- **Self-supervised:** registered real stacks, which train the model through
  - held-out stack prediction,
  - acquisition consistency,
  - equivariant imaging.

## Framework

<p align="center">
  <img src="assets/framework.png" width="95%" />
</p>

## Results

### Downstream segmentation (synthetic test sets)

CSF/GM/WM Dice and HD95 on IXI-T1, IXI-T2 and MEN, compared with the LR input and MS-HVED.

<p align="center">
  <img src="assets/synthetic_segmentation_res.png" width="90%" />
</p>

### Cortical surfaces on real clinical data

Gray-white and gray-CSF surfaces and cortical thickness (right hemisphere, medial view), compared with a separately acquired 3D reference.

<p align="center">
  <img src="assets/surface_rh_medial.png" width="90%" />
</p>

## Pre-trained Model

The model is hosted with MS-HVED as **model v2**.

| Model | Training Data | Link |
|-------|--------------|------|
| v2 | IXI T1 + T2 + KCH (supervised) + real clinical stacks (self-supervised) | [Download](https://huggingface.co/marshallhamzah/ms-hved) |

## Try it out

[HF-Space](https://marshallhamzah-ms-hved.hf.space/) (select *model v2*)

## Requirements

- Python 3.8+
- PyTorch 1.12+
- MONAI
- NiBabel, NumPy, SciPy
- ANTsPy and SimpleITK (preprocessing / registration)
- (Optional) Weights & Biases for experiment tracking

```bash
pip install -r requirements.txt
```

A `Dockerfile` is also provided.

## Data layout

Subject folders for real (unlabelled) and labelled native data hold registered stacks on a common grid:

```
subject_001/
  axial.nii.gz   coronal.nii.gz   sagittal.nii.gz   # registered LR stacks (any subset)
  hr.nii.gz                                         # labelled subjects only
```

HR-only datasets for the synthetic supervised branch are passed with `--csv_file` / `--base_dir` (or `--hr_image_dir`). LR stacks for these are simulated on the fly.

## Training

`--mode` selects the regime:

| Mode | Data |
|------|------|
| `supervised` | HR volumes (`--csv_file`/`--hr_image_dir`) or `--labelled_subject_dir` |
| `self_supervised` | `--unlabelled_subject_dir` only |
| `semi_supervised` | a labelled source **and** `--unlabelled_subject_dir` |

### Supervised

```bash
python train.py --mode supervised \
  --csv_file ixi_data.csv --base_dir /path/to/IXI --mri_classes T1 T2 \
  --model_dir ./runs/supervised \
  --output_shape 128 128 64 --epochs 300 --batch_size 1 --learning_rate 2e-4 \
  --is_fake_3d --use_perceptual --use_ssim --enable_obliqueness \
  --fov_augmentation_prob 1.0 --mixed_precision bf16
```

#### Acquisition model of the simulated stacks

Three independent options control how the synthetic LR stacks are simulated:

| Flag | Default | Alternative |
|------|---------|-------------|
| `--slice_spacing_mode` | `tied`: centre-to-centre spacing = slice thickness | `independent`: spacing from `--slice_spacing_range MIN MAX`, thickness from `--slice_thickness_range MIN MAX` (mm). Equal endpoints fix the value. Spacing ≥ thickness unless `--allow_slice_overlap` |
| `--slice_sampling` | `legacy_fft`: through-plane k-space crop | `physical`: blur in the stack's (possibly oblique) acquisition frame, then sample at the physical slice centres. The native stack, its resampling to the network grid and the FOV mask share one LR affine |
| `--slice_psf` | `legacy_trapezoid`: trapezoid of FWHM = thickness | `residual_gaussian`: Gaussian with σ_add = √max(σ_target² − σ_source², 0), where the target FWHM is the thickness and the source FWHM is `--source_psf_fwhm_mm` (required) |

The thickness sets the slice profile, and the spacing sets the slice centres and the LR affine. The in-plane PSF is unchanged in all modes. The spacing and thickness actually sampled are recorded per stack in `HRLRDataGenerator.last_geometry`.

Legacy simulator (same as omitting the flags):

```bash
python train.py --mode supervised \
  --csv_file ixi_data.csv --base_dir /path/to/IXI --mri_classes T1 T2 \
  --model_dir ./runs/supervised_legacy_sim \
  --output_shape 128 128 64 --epochs 300 --batch_size 1 --learning_rate 2e-4 \
  --is_fake_3d --use_perceptual --use_ssim --enable_obliqueness \
  --fov_augmentation_prob 1.0 --mixed_precision bf16 \
  --slice_spacing_mode tied --slice_sampling legacy_fft --slice_psf legacy_trapezoid
```

Physical sampling with independent spacing, still with the trapezoid profile (here 4 mm thick slices every 5 mm):

```bash
python train.py --mode supervised \
  --csv_file ixi_data.csv --base_dir /path/to/IXI --mri_classes T1 T2 \
  --model_dir ./runs/supervised_physical_sim \
  --output_shape 128 128 64 --epochs 300 --batch_size 1 --learning_rate 2e-4 \
  --is_fake_3d --use_perceptual --use_ssim --enable_obliqueness \
  --fov_augmentation_prob 1.0 --mixed_precision bf16 \
  --slice_spacing_mode independent --slice_thickness_range 4 4 --slice_spacing_range 5 5 \
  --slice_sampling physical --slice_psf legacy_trapezoid
```

Use ranges (e.g. `--slice_thickness_range 2 6 --slice_spacing_range 2 8`) to randomise the pair. Add `--slice_psf residual_gaussian --source_psf_fwhm_mm <FWHM>` for the residual Gaussian PSF.

### Semi-supervised fine-tuning

Start from a supervised checkpoint and add the self-supervised losses on real stacks:

```bash
python train.py --mode semi_supervised \
  --init_weights ./runs/supervised/mshved_orthogonal_best.pth \
  --csv_file ixi_data.csv --base_dir /path/to/IXI --mri_classes T1 T2 \
  --unlabelled_subject_dir /path/to/real/train --val_subject_dir /path/to/real/val \
  --model_dir ./runs/semi_finetune \
  --output_shape 128 128 64 --recon_spacing 1.0 --patch_jitter_mm 25 \
  --epochs 50 --batch_size 2 --learning_rate 5e-5 \
  --lambda_sup 1.0 --lambda_2to1 0.15 --lambda_1to1 0.025 --enable_1to1_ssl \
  --lambda_ei 0.05 --ei_max_degrees 30 --ssl_rampup_epochs 5 --ssl_all_combinations \
  --is_fake_3d --use_perceptual --use_ssim --enable_obliqueness \
  --balanced_orientation_combos --no_reconstruct_orientations \
  --fov_attenuation 0.7 --fov_augmentation_prob 1.0 --mixed_precision bf16
```

Self-supervised loss weights:

| Flag | Objective |
|------|-----------|
| `--lambda_2to1` | predict a held-out stack from the other two |
| `--lambda_1to1` (+ `--enable_1to1_ssl`) | predict a held-out stack from a single stack |
| `--lambda_dc` | acquisition (data) consistency with the observed stacks |
| `--lambda_ei` | equivariant imaging under random rotations (`--ei_max_degrees`) |
| `--ssl_rampup_epochs` | linear warm-up of the SSL terms |

### Missing orientations

Train with orientation dropout so the model works with any subset of stacks:

```bash
python train.py ... --orientation_dropout_prob 0.5 --min_orientations 1
python train.py ... --drop_orientations 0   # 0=Axial, 1=Coronal, 2=Sagittal
```

## Inference

### Preprocessing

Register the stacks to one of them and resample them onto a common 1 mm grid, with FOV masks:

```bash
python prepare4test.py -i axial.nii.gz coronal.nii.gz sagittal.nii.gz -o out/ --fixed 0 -v
```

### Single case

```bash
python infer.py \
  --input_stacks axial.nii.gz coronal.nii.gz sagittal.nii.gz \
  --fov_masks axial_fov_mask.nii.gz coronal_fov_mask.nii.gz sagittal_fov_mask.nii.gz \
  --model checkpoint.pth \
  --output sr_output.nii.gz
```

`infer.py` runs sliding-window inference (`--roi_size`, `--overlap`). Pass `--full_volume` to keep predictions outside the stacks' FOV, and `--compile` to enable `torch.compile`.

### Batch (folder of subjects)

```bash
python infer.py --input_stacks_root /path/to/subjects --model checkpoint.pth \
  --pattern_ax axial.nii.gz --pattern_cor coronal.nii.gz --pattern_sag sagittal.nii.gz \
  --pattern_fov_ax axial_fov_mask.nii.gz --pattern_fov_cor coronal_fov_mask.nii.gz \
  --pattern_fov_sag sagittal_fov_mask.nii.gz --allow_missing_stacks \
  --output_name ssmshved_prediction.nii.gz --skip_existing
```

### Missing orientations and sampling

```bash
# axial + coronal only
python infer.py --input_stacks axial.nii.gz coronal.nii.gz --orientation_mask 1 1 0 \
  --model checkpoint.pth --output sr_output.nii.gz

# several posterior samples for uncertainty estimation
python infer.py --input_stacks axial.nii.gz coronal.nii.gz sagittal.nii.gz \
  --model checkpoint.pth --output sr_output.nii.gz --num_samples 5
```

## Evaluation

```bash
python evaluate.py --help
```

## Acknowledgements

This work was supported by King's College London through the King's Doctoral College Africa Studentship.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{ssmshved2026,
  title     = {},
  author    = {},
  journal   = {},
  year      = {2026}
}
```
