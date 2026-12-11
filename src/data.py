"""
Data loading and generation for ms-hved training.
Includes comprehensive k-space artifact simulation and Physics-based PSF blurring.

This module simulates the MRI acquisition pipeline to generate synthetic Low-Resolution (LR) images
from High-Resolution (HR) ground truth. It models the physical degradation process including:
1.  **Slice Profile & Point Spread Function (PSF):** The physical blurring caused by RF excitation profiles and signal decay.
2.  **B1 Field Inhomogeneity:** Bias fields that cause smooth intensity variations.
3.  **Contrast Variation:** Gamma correction to simulate different T1/T2 weightings.
4.  **K-Space Artifacts:** Motion ghosting and spikes in the frequency domain.
5.  **Sampling Limits:** Resolution loss via FFT cropping (simulating limited k-space acquisition).
"""
import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from pathlib import Path
from typing import Optional, List, Union, Tuple, Dict
from monai.data import Dataset, CacheDataset
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, CropForegroundd, RandSpatialCropd, SpatialPadd,
    ToTensord, ScaleIntensityRangePercentiles,
    CenterSpatialCropd, RandAffined,
)


# --- Acquisition-model options (defaults reproduce the original simulator) ---
SLICE_SPACING_MODES = ("tied", "independent")
SLICE_SAMPLING_MODES = ("legacy_fft", "physical")
SLICE_PSF_MODES = ("legacy_trapezoid", "residual_gaussian")
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))   # 2.3548
# Through-plane axis of each stack in RAS: axial -> S (2), coronal -> A (1), sagittal -> R (0)
STACK_SLICE_AXIS = (2, 1, 0)


def convolve_axis(img: torch.Tensor, kernel: torch.Tensor, axis: int) -> torch.Tensor:
    """Zero-padded 1D convolution of a (C, D, H, W) volume along spatial ``axis``."""
    moved = img.movedim(axis + 1, -1)
    shape = moved.shape
    flat = moved.reshape(-1, 1, shape[-1])
    out = F.conv1d(flat, kernel.view(1, 1, -1).to(flat), padding=kernel.numel() // 2)
    return out.view(shape).movedim(-1, axis + 1)


def sample_slices(
    img: torch.Tensor,
    frame_affine: torch.Tensor,
    axis: int,
    spacing_mm: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Point-sample a (blurred) volume at physical slice centres along ``axis``.

    Slices are ``spacing_mm`` apart (centre to centre), centred on the working grid and
    kept inside it. The working grid (``frame_affine``) is the stack's acquisition frame,
    so oblique stacks are sampled along their own slice normal. In-plane positions are
    the grid's own, so only the slice axis is interpolated (linearly).

    Returns:
        (native LR volume, its 4x4 affine)
    """
    size = img.shape[axis + 1]
    voxel_mm = float(torch.linalg.norm(frame_affine[:3, axis]))
    step = spacing_mm / voxel_mm                    # slice step in working-grid voxels
    count = int(math.floor((size - 1) / step + 1e-6)) + 1
    first = (size - 1) / 2.0 - (count - 1) * step / 2.0
    lr_affine = frame_affine.clone()
    lr_affine[:3, 3] = frame_affine[:3, 3] + frame_affine[:3, axis] * first
    lr_affine[:3, axis] = frame_affine[:3, axis] * step
    lr_shape = list(img.shape[1:])
    lr_shape[axis] = count
    native = affine_resample_3d(img, frame_affine, lr_affine, tuple(lr_shape), mode="bilinear")
    return native, lr_affine


def fft_crop_slices(
    img: torch.Tensor,
    frame_affine: torch.Tensor,
    axis: int,
    factor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Legacy through-plane down-sampling by k-space cropping along ``axis``.

    FFT cropping samples working-grid index n = m * hr_size / lr_size along the slice
    axis, starting at n = 0, which gives the returned LR affine.

    Returns:
        (native LR volume, its 4x4 affine)
    """
    original_shape = img.shape
    spatial_axis = axis + 1
    new_size = int(round(original_shape[spatial_axis] / factor))

    fft_volume = torch.fft.fftn(img, dim=(1, 2, 3))
    fft_volume = torch.fft.fftshift(fft_volume, dim=(1, 2, 3))

    center_idx = original_shape[spatial_axis] // 2
    crop_start = center_idx - new_size // 2
    crop_end = crop_start + new_size

    if axis == 0:
        cropped_fft = fft_volume[:, crop_start:crop_end, :, :]
    elif axis == 1:
        cropped_fft = fft_volume[:, :, crop_start:crop_end, :]
    else:
        cropped_fft = fft_volume[:, :, :, crop_start:crop_end]

    cropped_fft = torch.fft.ifftshift(cropped_fft, dim=(1, 2, 3))
    scale_factor = new_size / original_shape[spatial_axis]
    img = torch.real(torch.fft.ifftn(cropped_fft, dim=(1, 2, 3))) * scale_factor
    lr_affine = frame_affine.clone()
    lr_affine[:3, axis] *= original_shape[spatial_axis] / new_size
    return img, lr_affine


class SliceProfilePhysics(nn.Module):
    """
    Simulates the physical blurring caused by the MRI scanner's slice selection profile and in-plane sampling.

    **MRI Physical Representation:**
    In a real MRI scanner, a 2D slice is not a perfect geometric plane. It has a thickness determined
    by the Radio Frequency (RF) excitation pulse.
    - **Through-Plane (Slice Direction):** The RF pulse excites spins within a "slab." The sensitivity profile
      across this slab is rarely a perfect rectangle (Boxcar). It is often trapezoidal or Gaussian due to
      hardware limits on the RF pulse duration (truncated Sinc pulses). This causes "Partial Volume Effects"
      where signal from adjacent tissues bleeds into the slice.
    - **In-Plane (Phase/Frequency Directions):** Blurring occurs due to T2* relaxation during readout
      and finite sampling windows, typically modeled as a Point Spread Function (PSF).

    This class replaces generic Gaussian blurring with physically programmable kernels to accurately
    model these distinct behaviors.

    Args:
        profile_type (str): The shape of the slice sensitivity profile.
            - 'boxcar': Ideal rectangular profile (perfect slice selection).
            - 'gaussian': Standard approximation (often used in simple simulations).
            - 'trapezoid': Realistic profile for most clinical scanners (flat top with fading edges).
        edge_width (float): For 'trapezoid', the fraction of the slice thickness that is the "slope"
            (transition region). Represents the imperfect sharp cutoff of the RF pulse.
    """
    
    def __init__(self, profile_type='trapezoid', edge_width=0.1,
                 slice_psf='legacy_trapezoid', source_psf_fwhm_mm=None):
        """
        Args:
            profile_type: 'gaussian', 'boxcar' (ideal), or 'trapezoid' (realistic).
            edge_width: For trapezoid, how much of the slice is the "slope" (0.0-0.5).
                        0.1 means 10% on left and 10% on right are fading out.
            slice_psf: Slice-axis PSF when the slice axis is passed explicitly.
                'legacy_trapezoid' uses ``profile_type`` at the target thickness.
                'residual_gaussian' adds only the Gaussian blur missing between the
                source PSF and a Gaussian of FWHM = target thickness.
            source_psf_fwhm_mm: Through-plane PSF FWHM of the HR source in mm
                (required for 'residual_gaussian'; not the HR voxel spacing).
        """
        super().__init__()
        if slice_psf not in SLICE_PSF_MODES:
            raise ValueError(f"slice_psf must be one of {SLICE_PSF_MODES}, got {slice_psf!r}")
        if slice_psf == 'residual_gaussian':
            if source_psf_fwhm_mm is None or not source_psf_fwhm_mm >= 0:
                raise ValueError("slice_psf='residual_gaussian' needs source_psf_fwhm_mm >= 0 "
                                 "(the HR source's through-plane PSF FWHM in mm)")
        self.profile_type = profile_type
        self.edge_width = edge_width
        self.slice_psf = slice_psf
        self.source_psf_fwhm_mm = source_psf_fwhm_mm

    def residual_sigma_mm(self, thickness_mm):
        """Added Gaussian sigma (mm) taking a source PSF of FWHM ``source_psf_fwhm_mm`` to a
        Gaussian of FWHM ``thickness_mm``: sqrt(max(sigma_target^2 - sigma_source^2, 0))."""
        sigma_target = float(thickness_mm) / FWHM_PER_SIGMA
        sigma_source = float(self.source_psf_fwhm_mm) / FWHM_PER_SIGMA
        return math.sqrt(max(sigma_target ** 2 - sigma_source ** 2, 0.0))

    @staticmethod
    def gaussian_kernel(sigma_vox, device):
        """Normalised Gaussian (support +-4 sigma) in grid units; None for sigma 0 (identity)."""
        if sigma_vox <= 0:
            return None
        half = max(1, int(math.ceil(4.0 * sigma_vox)))
        grid = torch.arange(-half, half + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (grid / sigma_vox) ** 2)
        return kernel / kernel.sum()

    def get_slice_kernel(self, thickness_mm, current_res_mm, device):
        """
        Generates the 1D convolution kernel representing the slice sensitivity profile.
        
        Args:
            thickness_mm (float): The target slice thickness to simulate.
            current_res_mm (float): The current resolution of the input image.
            device (torch.device): Device to create tensors on.
            
        Returns:
            torch.Tensor: Normalized 1D kernel.
        """
        
        # Calculate kernel size in voxels
        # We need enough support to capture the profile
        scale = thickness_mm / current_res_mm
        kernel_size = int(math.ceil(scale * 3)) 
        if kernel_size % 2 == 0: kernel_size += 1
        
        # Centred integer offsets. (The previous linspace(-k//2, k//2, k) evaluated -k//2 as
        # (-k)//2, which shifted the grid by half a voxel and stretched it.)
        grid = (torch.arange(kernel_size, device=device) - kernel_size // 2).float()
        
        # Normalize grid relative to slice thickness (0.5 = half thickness)
        x = grid / scale 

        if self.profile_type == 'boxcar':
            # Ideal rectangular profile: 1 inside [-0.5, 0.5], 0 outside
            kernel = (x.abs() <= 0.5).float()
            
        elif self.profile_type == 'gaussian':
            # Standard approximation (FWHM = thickness)
            # sigma corresponding to FWHM=1 is 1 / 2.355 = 0.4246
            sigma = 0.4246
            kernel = torch.exp(-0.5 * (x / sigma) ** 2)
            
        elif self.profile_type == 'trapezoid':
            # Realistic profile: Flat top with sloping edges
            # Width of the flat top
            flat_width = 0.5 - self.edge_width
            
            # Mask for flat region
            flat_mask = (x.abs() <= flat_width).float()
            
            # Mask for slopes
            slope_mask = ((x.abs() > flat_width) & (x.abs() <= 0.5)).float()
            
            # Linear decay on slopes
            # Dist from edge start / edge width
            slope_val = 1.0 - (x.abs() - flat_width) / self.edge_width
            
            kernel = flat_mask + slope_mask * slope_val
            
        else:
            raise ValueError(f"Unknown profile: {self.profile_type}")

        # Energy conservation (area under curve must be 1)
        return kernel / kernel.sum()

    @staticmethod
    def in_plane_kernel(device):
        """Fixed in-plane Gaussian PSF (sigma ~0.42 voxel, T2* decay)."""
        sigma = 0.42
        k_grid = torch.arange(5, device=device) - 5 // 2
        kernel = torch.exp(-0.5 * (k_grid / sigma) ** 2)
        return kernel / kernel.sum()

    def forward(self, img, resolution, thickness, slice_axis=None):
        """
        Applies the physics-based blurring to the input volume.

        This method identifies the "Slice Select" direction (the one with the lowest resolution/highest thickness)
        and applies the specific Slice Profile kernel. For the other two directions (In-Plane), it applies
        a standard PSF blur.

        Args:
            img (torch.Tensor): Input image tensor (C, D, H, W).
            resolution (torch.Tensor): Current voxel size of the input [res_D, res_H, res_W].
            thickness (torch.Tensor): Target slice thickness to simulate [thick_D, thick_H, thick_W].
            slice_axis (int, optional): Known slice axis of the stack. ``None`` keeps the
                legacy behaviour (axis inferred from thickness / resolution).
        """
        if slice_axis is None:
            return self._legacy_forward(img, resolution, thickness)
        device = img.device
        for i in range(3):
            if i != slice_axis:
                kernel = self.in_plane_kernel(device)        # unchanged in-plane PSF
            elif self.slice_psf == 'residual_gaussian':
                sigma_vox = self.residual_sigma_mm(thickness[i]) / float(resolution[i])
                kernel = self.gaussian_kernel(sigma_vox, device)   # None = identity
            elif float(thickness[i] / resolution[i]) > 1.1:
                kernel = self.get_slice_kernel(thickness[i], resolution[i], device)
            else:
                kernel = self.in_plane_kernel(device)        # as legacy for thin slices
            if kernel is not None:
                img = convolve_axis(img, kernel, i)
        return img

    def _legacy_forward(self, img, resolution, thickness):
        device = img.device

        # Identify the slice dimension (the one with largest thickness/resolution ratio)
        # Usually MRI stacks are anisotropic, so the "thick" axis is the slice axis.
        factors = thickness / resolution
        slice_dim_idx = torch.argmax(factors).item()
        
        # We process dimensions 1, 2, 3 (D, H, W)
        for i in range(3):
            
            # CASE A: Through-Plane (Slice Selection Axis)
            # Apply the specific slice profile (Boxcar/Trapezoid/Gaussian)
            if i == slice_dim_idx and factors[i] > 1.1: # Only if actually thick
                kernel = self.get_slice_kernel(thickness[i], resolution[i], device)
                
            # CASE B: In-Plane (Frequency/Phase Encoding Axes)
            # Apply standard PSF (Gaussian) due to T2* decay and sampling
            else:
                # Use standard Gaussian approximation for in-plane PSF
                # Sigma is small (approx 0.5-0.8 pixels) for in-plane
                sigma = 0.42  # ~0.42 pixels (T2* decay PSF)
                
                k_size = 5
                k_grid = torch.arange(k_size, device=device) - k_size//2
                kernel = torch.exp(-0.5 * (k_grid / sigma) ** 2)
                kernel = kernel / kernel.sum()

            # --- Convolve ---
            # Reshape kernel for conv1d: (1, 1, K)
            kernel = kernel.view(1, 1, -1)
            padding = kernel.shape[-1] // 2
            
            # Permute dimensions to apply 1D conv on the current axis
            if i == 0:   # D
                img_in = img.permute(0, 2, 3, 1) # (C, H, W, D)
            elif i == 1: # H
                img_in = img.permute(0, 1, 3, 2) # (C, D, W, H)
            else:        # W
                img_in = img  # W is already the last dim
            
            # Flatten non-active dims into batch
            shape_before = img_in.shape
            # Combine all dims except the last one (the active one)
            img_flat = img_in.reshape(-1, 1, shape_before[-1]) 
            
            # Apply Convolution
            img_filtered = F.conv1d(img_flat, kernel, padding=padding)
            
            # Un-flatten and un-permute
            img_out = img_filtered.view(shape_before)
            
            if i == 0:
                img = img_out.permute(0, 3, 1, 2)
            elif i == 1:
                img = img_out.permute(0, 1, 3, 2)
            else:
                img = img_out 
                
        return img


class BiasFieldCorruption(nn.Module):
    """
    Simulates MRI bias field (B1 inhomogeneity) artifacts.

    **MRI Physical Representation:**
    In MRI, the transmit/receive coils are not perfectly uniform. The sensitivity of the
    Radio Frequency (RF) coils varies across space, especially in older scanners or with
    surface coils. This causes low-frequency intensity variations where some parts of the
    brain appear brighter or darker than others, despite having the same tissue type.
    This is often called "intensity non-uniformity" (INU) or "shading."

    The bias field is modeled as a multiplicative field that varies smoothly over the image volume.

    Args:
        bias_field_std (float): Standard deviation of the bias field coefficients.
            Higher values create stronger shading effects (simulating poorer coil homogeneity).
        bias_scale (float): Scale factor for the bias field resolution.
            Controls the "frequency" of the shading. Smaller values mean very smooth,
            gradual shading (typical of body coils); larger values allow for more localized
            variations (typical of multi-channel surface coils).
        prob (float): Probability of applying this corruption.

    Input Shape:
        (B, C, D, H, W) - Batch of 3D volumes

    Output Shape:
        (B, C, D, H, W) - Corrupted volumes with bias field applied

    Example:
        >>> bias_corruptor = BiasFieldCorruption(
        ...     bias_field_std=0.3,
        ...     bias_scale=0.025,
        ...     prob=0.98
        ... )
        >>> input_volume = torch.randn(2, 1, 128, 128, 128)
        >>> corrupted = bias_corruptor(input_volume)
        >>> # Corrupted volume has smooth intensity variations
    """

    def __init__(
        self, bias_field_std: float = 0.3, bias_scale: float = 0.025, prob: float = 0.98
    ):
        super().__init__()
        self.bias_field_std = bias_field_std
        self.bias_scale = bias_scale
        self.prob = prob

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Applies a multiplicative bias field to the input volume.

        Args:
            image: Input tensor of shape (B, C, D, H, W)

        Returns:
            Corrupted tensor of shape (B, C, D, H, W) with multiplicative bias field
        """
        if torch.rand(1).item() > self.prob:
            return image

        batch_size = image.shape[0]
        spatial_shape = image.shape[2:]
        device = image.device
        outputs = []

        for b in range(batch_size):
            img = image[b : b + 1]

            # Generate low-resolution bias field coefficients
            bias_shape = [max(1, int(s * self.bias_scale)) for s in spatial_shape]
            bias_coeffs = (
                torch.randn(1, 1, *bias_shape, device=device) * self.bias_field_std
            )

            # Upsample to image size (creates smooth bias field)
            bias_field = F.interpolate(
                bias_coeffs, size=list(spatial_shape), mode="trilinear", align_corners=False
            )

            # Convert to multiplicative field and apply
            bias_field = torch.exp(bias_field)
            img = img * bias_field
            outputs.append(img)

        return torch.cat(outputs, dim=0)


class IntensityAugmentation(nn.Module):
    """
    Simulates variations in MRI contrast mechanisms and sensor dynamics.

    **MRI Physical Representation:**
    1. **Clipping:** Simulates the dynamic range limits of the MRI receiver/ADC (Analog-to-Digital Converter).
       Extremely high signal intensities (e.g., from fat or flow artifacts) can saturate the sensor.
    2. **Gamma Correction:** Simulates variations in tissue contrast (T1/T2 weighting).
       Different pulse sequences (TE, TR settings) produce different contrast curves.
       A power-law transform approximates these non-linear relationships between proton density
       and final pixel intensity.
       - Gamma < 1: Simulates images with brighter mid-tones (e.g., PD-weighted).
       - Gamma > 1: Simulates images with darker mid-tones (higher contrast).

    Gamma correction: I_out = I_in^(exp(γ)) where γ ~ N(0, gamma_std)

    Args:
        clip: Clipping bounds. Options:
             - float: Clip to [0, clip]
             - tuple: Clip to [clip[0], clip[1]]
             - False: No clipping
             Default: 300
        gamma_std: Standard deviation of gamma parameter for gamma correction.
                  Gamma is sampled from N(0, gamma_std). Higher = stronger variation.
                  Default: 0.5
        channel_wise: If True, apply different gamma per channel. If False, same
                     gamma for all channels. Default: False
        prob_gamma: Probability of applying gamma correction. Default: 0.95

    Input Shape:
        (B, C, D, H, W) - Batch of 3D volumes

    Output Shape:
        (B, C, D, H, W) - Augmented volumes

    Example:
        >>> intensity_aug = IntensityAugmentation(
        ...     clip=300,
        ...     gamma_std=0.5,
        ...     prob_gamma=0.95
        ... )
        >>> input_volume = torch.randn(2, 1, 128, 128, 128).abs() * 100
        >>> augmented = intensity_aug(input_volume)
        >>> # Augmented volume has clipped values and modified contrast
    """

    def __init__(
        self,
        clip: Union[float, Tuple[float, float], bool] = 300,
        gamma_std: float = 0.5,
        channel_wise: bool = False,
        prob_gamma: float = 0.95,
    ):
        super().__init__()
        self.clip = clip
        self.gamma_std = gamma_std
        self.channel_wise = channel_wise
        self.prob_gamma = prob_gamma

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Apply intensity augmentations to input volumes.

        Args:
            image: Input tensor of shape (B, C, D, H, W)

        Returns:
            Augmented tensor of shape (B, C, D, H, W)
        """
        batch_size, n_channels = image.shape[:2]
        ndims = len(image.shape) - 2
        device = image.device

        # 1. Clip outliers
        if self.clip:
            if isinstance(self.clip, (int, float)):
                image = torch.clamp(image, 0, self.clip)
            else:
                image = torch.clamp(image, self.clip[0], self.clip[1])

        # 2. Gamma augmentation (power-law transform)
        if self.gamma_std > 0 and torch.rand(1).item() < self.prob_gamma:
            if self.channel_wise:
                # Different gamma per channel
                gamma = (
                    torch.randn(batch_size, n_channels, *([1] * ndims), device=device)
                    * self.gamma_std
                )
            else:
                # Same gamma for all channels
                gamma = (
                    torch.randn(batch_size, 1, *([1] * ndims), device=device)
                    * self.gamma_std
                )

            # Apply power transform: I^(exp(gamma))
            image = torch.pow(image.clamp(min=1e-7), torch.exp(gamma))

        return image


class SampleResolution(nn.Module):
    """
    Simulates the selection of MRI acquisition protocols (Field of View and Matrix Size).

    Note: This class is a standalone utility and is NOT used by the main training pipeline.
    Resolution sampling in HRLRDataGenerator is handled by _create_orthogonal_resolutions().

    **MRI Physical Representation:**
    MRI scanners are configured by technicians to acquire data at specific resolutions.
    - **Isotropic:** High-resolution 3D scans (e.g., MP-RAGE) often have 1x1x1 mm voxels.
    - **Anisotropic:** Fast clinical 2D scans (e.g., T2-weighted turbo spin echo) typically
      have high in-plane resolution (e.g., 0.5 mm) but thick slices (e.g., 5.0 mm) to save time.

    This class randomizes these parameters to train the model to handle diverse
    clinical scenarios, from high-quality research scans to rapid emergency protocols.

    This is crucial for training models that must handle diverse acquisition protocols,
    such as:
    - T1 scans: typically 1×1×1mm isotropic
    - T2 scans: often 0.5×0.5×3mm anisotropic
    - Clinical scans: highly variable (1×1×5mm common)

    Args:
        min_resolution: Minimum resolution (highest quality) in mm for each axis.
                       Example: [1.0, 1.0, 1.0]
        max_res_iso: Maximum isotropic resolution (lowest quality) in mm.
                    Example: [1.0, 1.0, 1.0] for 1mm isotropic
                    Can be None if only anisotropic is used.
        max_res_aniso: Maximum anisotropic resolution in mm for each axis.
                      Example: [9.0, 9.0, 9.0]
                      Can be None if only isotropic is used.
        prob_iso: Probability of sampling isotropic resolution (vs anisotropic).
                 Default: 0.05 (95% anisotropic, 5% isotropic)
        prob_min: Probability of using minimum (highest quality) resolution.
                 Default: 0.05
        return_thickness: If True, also returns slice thickness (can differ from resolution).
                         Default: True

    Returns:
        If return_thickness=False:
            resolution: Tensor of shape (batch_size, 3) with sampled resolutions
        If return_thickness=True:
            (resolution, thickness): Tuple of tensors, both shape (batch_size, 3)

    Example:
        >>> res_sampler = SampleResolution(
        ...     min_resolution=[1.0, 1.0, 1.0],
        ...     max_res_iso=[1.0, 1.0, 1.0],
        ...     max_res_aniso=[9.0, 9.0, 9.0],
        ...     prob_iso=0.02,
        ...     prob_min=0.1
        ... )
        >>> resolution, thickness = res_sampler(batch_size=4)
        >>> print(resolution.shape)  # (4, 3)
        >>> # Example: [[1.0, 1.0, 5.2], [1.0, 1.0, 7.8], ...]
    """

    def __init__(
        self,
        min_resolution: List[float],
        max_res_iso: Optional[List[float]] = None,
        max_res_aniso: Optional[List[float]] = None,
        prob_iso: float = 0.05,
        prob_min: float = 0.05,
        return_thickness: bool = True,
    ):
        super().__init__()
        self.min_res = torch.tensor(min_resolution, dtype=torch.float32)
        self.max_res_iso = (
            torch.tensor(max_res_iso, dtype=torch.float32) if max_res_iso else None
        )
        self.max_res_aniso = (
            torch.tensor(max_res_aniso, dtype=torch.float32) if max_res_aniso else None
        )
        self.prob_iso = prob_iso
        self.prob_min = prob_min
        self.return_thickness = return_thickness
        self.n_dims = len(min_resolution)

        assert (max_res_iso is not None) or (max_res_aniso is not None), (
            "At least one of max_res_iso or max_res_aniso must be provided"
        )

    def forward(
        self, batch_size: int
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Sample random resolutions for a batch.

        Args:
            batch_size: Number of resolution samples to generate

        Returns:
            If return_thickness=False: resolution tensor of shape (batch_size, 3)
            If return_thickness=True: tuple of (resolution, thickness), both (batch_size, 3)
        """
        device = self.min_res.device

        # Determine which samples are isotropic vs anisotropic
        if (self.max_res_iso is not None) and (self.max_res_aniso is not None):
            use_iso = torch.rand(batch_size, device=device) < self.prob_iso
        elif self.max_res_iso is not None:
            use_iso = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            use_iso = torch.zeros(batch_size, dtype=torch.bool, device=device)

        resolution = torch.zeros(batch_size, self.n_dims, device=device)

        for b in range(batch_size):
            if use_iso[b]:
                # Isotropic: same resolution for all dimensions
                res_val = (
                    torch.rand(1, device=device) * (self.max_res_iso - self.min_res)
                    + self.min_res
                )
                resolution[b] = res_val[0]
            else:
                # Anisotropic: one dimension has high res, others have low res
                high_res_dim = torch.randint(0, self.n_dims, (1,), device=device).item()
                for d in range(self.n_dims):
                    if d == high_res_dim:
                        resolution[b, d] = (
                            torch.rand(1, device=device)
                            * (self.max_res_aniso[d] - self.min_res[d])
                            + self.min_res[d]
                        )
                    else:
                        resolution[b, d] = self.min_res[d]

        # Apply minimum resolution override
        use_min = torch.rand(batch_size, device=device) < self.prob_min
        resolution[use_min] = self.min_res.unsqueeze(0).expand(use_min.sum(), -1)

        if self.return_thickness:
            # Slice thickness >= voxel resolution (physically correct)
            thickness = resolution.clone()
            return resolution, thickness
        else:
            return resolution


# ---- Utility Functions for Affine Transformations and Resampling ---
def euler_to_rotation_matrix(
    rx: float, ry: float, rz: float, device: torch.device = None
) -> torch.Tensor:
    """Convert Euler angles (radians) to a 3x3 rotation matrix.

    Uses extrinsic Rz @ Ry @ Rx convention.

    Args:
        rx: Rotation around x-axis in radians.
        ry: Rotation around y-axis in radians.
        rz: Rotation around z-axis in radians.
        device: Torch device for the output.

    Returns:
        3x3 rotation matrix.
    """
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    # fmt: off
    R = torch.tensor([
        [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
        [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
        [-sy,     sx * cy,                cx * cy               ],
    ], dtype=torch.float32, device=device)
    # fmt: on
    return R


def build_lr_affine(
    hr_affine: torch.Tensor,
    through_plane_axis: int,
    lr_spacing_tp: float,
    hr_spacing_tp: float,
    lr_shape: Tuple[int, int, int],
    hr_shape: Tuple[int, int, int],
    rotation_angles: Optional[Tuple[float, float, float]] = None,
) -> torch.Tensor:
    """Build the LR native-space affine matrix.

    Starts from the HR affine, scales the through-plane column to reflect
    the LR voxel spacing, optionally applies a rotation (obliqueness), and
    adjusts the translation so the LR and HR FOV centers coincide in world
    space.

    Args:
        hr_affine: 4x4 HR grid affine matrix.
        through_plane_axis: Index (0, 1, or 2) of the through-plane axis.
        lr_spacing_tp: LR voxel spacing along the through-plane axis (mm).
        hr_spacing_tp: HR voxel spacing along the through-plane axis (mm).
        lr_shape: Spatial shape (D, H, W) of the native LR volume.
        hr_shape: Spatial shape (D, H, W) of the HR target grid.
        rotation_angles: Optional (rx, ry, rz) in radians for obliqueness.

    Returns:
        4x4 LR affine matrix.
    """
    device = hr_affine.device
    T_lr = hr_affine.clone()

    # Scale through-plane column to LR spacing
    scale = lr_spacing_tp / hr_spacing_tp
    T_lr[:3, through_plane_axis] = T_lr[:3, through_plane_axis] * scale

    # Apply rotation (obliqueness)
    if rotation_angles is not None:
        rx, ry, rz = rotation_angles
        R = euler_to_rotation_matrix(rx, ry, rz, device=device)
        T_lr[:3, :3] = R @ T_lr[:3, :3]

    # Align centers: compute world-space center of HR and LR FOVs
    hr_center = torch.tensor(
        [(s - 1) / 2.0 for s in hr_shape], dtype=torch.float32, device=device
    )
    lr_center = torch.tensor(
        [(s - 1) / 2.0 for s in lr_shape], dtype=torch.float32, device=device
    )

    # World-space positions of the centers
    hr_center_world = hr_affine[:3, :3] @ hr_center + hr_affine[:3, 3]
    lr_center_world = T_lr[:3, :3] @ lr_center + T_lr[:3, 3]

    # Shift LR origin so centers coincide
    T_lr[:3, 3] += hr_center_world - lr_center_world

    return T_lr


def _quantile(x: torch.Tensor, q: float) -> torch.Tensor:
    """``torch.quantile`` (linear interpolation) without its 16M-element input limit."""
    x = x.flatten()
    if x.numel() <= 16_000_000:
        return torch.quantile(x, q)
    position = q * (x.numel() - 1)
    lower = int(math.floor(position))
    below = torch.kthvalue(x, lower + 1).values
    if position == lower:
        return below
    above = torch.kthvalue(x, lower + 2).values
    return below + (above - below) * (position - lower)


def affine_resample_3d(
    volume: torch.Tensor,
    source_affine: torch.Tensor,
    target_affine: torch.Tensor,
    target_shape: Tuple[int, int, int],
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resample a 3D volume between coordinate systems using affine matrices.

    For each voxel in the target grid, computes the corresponding source-space
    coordinate via ``M = inv(T_source) @ T_target`` and samples using
    ``grid_sample``.

    Args:
        volume: Source volume (C, D, H, W).
        source_affine: 4x4 affine of the source volume.
        target_affine: 4x4 affine of the target grid.
        target_shape: Spatial dimensions (D, H, W) of the target grid.
        mode: Interpolation mode — ``'bilinear'`` or ``'nearest'``.

    Returns:
        Resampled volume (C, *target_shape).
    """
    device = volume.device
    C = volume.shape[0]
    src_shape = volume.shape[1:]  # (D_s, H_s, W_s)
    tgt_D, tgt_H, tgt_W = target_shape

    # Mapping: target voxel -> source voxel
    M = torch.linalg.inv(source_affine) @ target_affine  # (4, 4)

    # Build meshgrid of target voxel coordinates
    grid_d = torch.arange(tgt_D, dtype=torch.float32, device=device)
    grid_h = torch.arange(tgt_H, dtype=torch.float32, device=device)
    grid_w = torch.arange(tgt_W, dtype=torch.float32, device=device)
    # (D, H, W) grids
    gd, gh, gw = torch.meshgrid(grid_d, grid_h, grid_w, indexing="ij")

    # Homogeneous coordinates: (D*H*W, 4)
    ones = torch.ones_like(gd)
    coords = torch.stack([gd, gh, gw, ones], dim=-1)  # (D, H, W, 4)
    coords_flat = coords.reshape(-1, 4)  # (N, 4)

    # Transform to source voxel space: (4, 4) @ (4, N) -> (4, N)
    src_coords = (M @ coords_flat.T).T[:, :3]  # (N, 3) — (d, h, w)

    # Normalize to [-1, 1] for grid_sample (align_corners=True)
    # grid_sample expects (x, y, z) = (W, H, D) ordering
    src_d = src_coords[:, 0]
    src_h = src_coords[:, 1]
    src_w = src_coords[:, 2]

    norm_w = 2.0 * src_w / (src_shape[2] - 1) - 1.0 if src_shape[2] > 1 else src_w * 0.0
    norm_h = 2.0 * src_h / (src_shape[1] - 1) - 1.0 if src_shape[1] > 1 else src_h * 0.0
    norm_d = 2.0 * src_d / (src_shape[0] - 1) - 1.0 if src_shape[0] > 1 else src_d * 0.0

    # grid_sample 5D: input (N, C, D, H, W), grid (N, D, H, W, 3) with last dim = (x, y, z) = (W, H, D)
    grid = torch.stack([norm_w, norm_h, norm_d], dim=-1)  # (N, 3)
    grid = grid.reshape(1, tgt_D, tgt_H, tgt_W, 3)  # (1, D, H, W, 3)

    # Add batch dim to volume: (1, C, D_s, H_s, W_s)
    vol_5d = volume.unsqueeze(0)

    resampled = F.grid_sample(
        vol_5d, grid, mode=mode, padding_mode="zeros", align_corners=True
    )

    return resampled.squeeze(0)  # (C, D, H, W)


def resample_with_fov_mask(
    lr_volume: torch.Tensor,
    lr_affine: torch.Tensor,
    hr_affine: torch.Tensor,
    hr_shape: Tuple[int, int, int],
    mode: str = "bilinear",
    support_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resample an LR volume to the HR grid and compute the FOV mask.

    Uses the "dummy mask trick": resamples a mask volume alongside the
    actual image. Out-of-bounds voxels become 0, producing a binary FOV
    validity mask. If ``support_mask`` is provided it replaces the default
    all-ones dummy, encoding which LR voxels survived the FOV slice drop.

    Args:
        lr_volume: Native LR volume (C, D', H', W').
        lr_affine: 4x4 affine of the LR volume.
        hr_affine: 4x4 affine of the HR target grid.
        hr_shape: Spatial dimensions (D, H, W) of the HR grid.
        mode: Interpolation mode for the image (``'bilinear'``).
        support_mask: Optional (1, D', H', W') binary mask where 1 means the
            voxel is valid. When ``None``, an all-ones mask is used.

    Returns:
        Tuple of (resampled_image, fov_mask), each (C, D, H, W).
        ``fov_mask`` is 1 where voxels are **missing** (out-of-bounds in the
        LR stack or dropped by FOV slice drop), 0 where valid LR data exists.
    """
    # Resample image
    resampled_image = affine_resample_3d(
        lr_volume, lr_affine, hr_affine, hr_shape, mode=mode
    )

    # Resample mask with nearest-neighbor
    # The raw result is 1 where valid, 0 where out-of-bounds or dropped.
    # Invert so that 1 = missing, 0 = valid.
    if support_mask is not None:
        dummy = support_mask
    else:
        dummy = torch.ones(1, *lr_volume.shape[1:], device=lr_volume.device)
    validity_mask = affine_resample_3d(
        dummy, lr_affine, hr_affine, hr_shape, mode="nearest"
    )
    fov_mask = 1.0 - validity_mask

    return resampled_image, fov_mask


# ---  Artifact Helpers (Motion, Spikes, Aliasing) ---

def apply_kspace_motion_ghosting(volume: torch.Tensor, axis: int, intensity: float = 0.5, num_ghosts: int = 2) -> torch.Tensor:
    """
    Simulates motion artifacts (ghosting) in K-space.

    **MRI Physical Representation:**
    Patient movement during the acquisition (especially during the Phase Encoding step) causes
    positional inconsistencies in the frequency data. This manifests as "ghosts" or faint copies
    of the anatomy propagated along the Phase Encoding direction.
    
    This function applies a phase error modulation in K-space to mathematically reproduce this effect.
    """
    k_space = torch.fft.fftn(volume, dim=(1, 2, 3))
    k_space = torch.fft.fftshift(k_space, dim=(1, 2, 3))
    dims = volume.shape[1:]
    phase_axis_len = dims[axis]
    indices = torch.arange(phase_axis_len, device=volume.device)
    phase_error = torch.exp(1j * intensity * torch.sin(2 * np.pi * num_ghosts * indices / phase_axis_len))
    view_shape = [1, 1, 1, 1]
    view_shape[axis + 1] = phase_axis_len
    phase_error = phase_error.view(*view_shape)
    k_space_corrupted = k_space * phase_error
    k_space_corrupted = torch.fft.ifftshift(k_space_corrupted, dim=(1, 2, 3))
    return torch.abs(torch.fft.ifftn(k_space_corrupted, dim=(1, 2, 3)))

def apply_kspace_spike(volume: torch.Tensor, intensity: float = 5.0) -> torch.Tensor:
    """
    Simulates RF spikes (zipper artifacts).

    **MRI Physical Representation:**
    Stray radio frequency (RF) interference (e.g., from a light bulb or unshielded equipment)
    can appear as a high-intensity "spike" at a specific point in K-space.
    When reconstructed via Inverse FFT, a single point in K-space transforms into a 
    periodic stripe or "herringbone" pattern across the entire image.
    """
    k_space = torch.fft.fftn(volume, dim=(1, 2, 3))
    C, D, H, W = volume.shape
    rd, rh, rw = torch.randint(0, D, (1,)), torch.randint(0, H, (1,)), torch.randint(0, W, (1,))
    spike_val = torch.max(torch.abs(k_space)) * intensity
    k_space[:, rd, rh, rw] += spike_val
    return torch.abs(torch.fft.ifftn(k_space, dim=(1, 2, 3)))

def apply_aliasing(volume: torch.Tensor, axis: int, fold_pct: float = 0.2) -> torch.Tensor:
    """
    Simulates wrap-around aliasing (fold-over artifacts).

    **MRI Physical Representation:**
    If the Field of View (FOV) is smaller than the anatomy in the Phase Encoding direction,
    signal from outside the FOV "wraps around" to the opposite side of the image.
    This is common in abdominal or shoulder MRI where the body extends beyond the selected box.
    """
    dims = list(volume.shape)
    spatial_axis = axis + 1
    original_size = dims[spatial_axis]
    shift = int(original_size * fold_pct / 2)
    wrapped = torch.roll(volume, shifts=shift, dims=spatial_axis) * 0.5 + \
              torch.roll(volume, shifts=-shift, dims=spatial_axis) * 0.5
    return (volume + wrapped) / 1.5


# --- FOV Slice Drop Helper ---

def _apply_fov_slice_drop(
    volume: torch.Tensor,
    through_plane_axis: int,
    keep_fraction: float,
    force_both_sides: bool = True,
    drop_from_start: Optional[bool] = None,
) -> torch.Tensor:
    """Zero out edge slices along the through-plane axis.

    Args:
        volume: (C, D, H, W) tensor.
        through_plane_axis: Spatial axis index (0=D, 1=H, 2=W).
        keep_fraction: Fraction of slices to keep (0, 1].
        force_both_sides: If True, drop from both ends equally.
        drop_from_start: When ``force_both_sides=False``, controls which end
            to drop. ``None`` samples randomly. Pass an explicit boolean to
            share the same side across paired calls (e.g. image + support).

    Returns:
        Same-shape tensor with edge slices zeroed.
    """
    output = volume.clone()
    axis = through_plane_axis + 1  # offset for channel dim
    axis_size = volume.shape[axis]
    n_keep = max(1, int(axis_size * keep_fraction))
    n_drop = axis_size - n_keep

    if n_drop == 0:
        return output

    if force_both_sides:
        drop_left = n_drop // 2
        drop_right = n_drop - drop_left
        slices_left = [slice(None)] * volume.ndim
        slices_left[axis] = slice(0, drop_left)
        output[tuple(slices_left)] = 0
        if drop_right > 0:
            slices_right = [slice(None)] * volume.ndim
            slices_right[axis] = slice(axis_size - drop_right, axis_size)
            output[tuple(slices_right)] = 0
    else:
        if drop_from_start is None:
            drop_from_start = torch.rand(1).item() < 0.5
        slices = [slice(None)] * volume.ndim
        if drop_from_start:
            slices[axis] = slice(0, n_drop)
        else:
            slices[axis] = slice(axis_size - n_drop, axis_size)
        output[tuple(slices)] = 0

    return output


# ---  Main Simulator Class ---

class MRIArtifactSimulator(torch.nn.Module):
    """
    The physics engine that orchestrates the degradation pipeline.

    **Simulation Pipeline:**
    1.  **Slice Profile (Physics-Based):** Applies realistic slice blurring (Trapezoidal/Boxcar) before downsampling.
    2.  **K-Space Corruptions:** Transforms data to frequency domain to add Motion Ghosts and RF Spikes.
    3.  **Aliasing:** Simulates FOV wrap-around in spatial domain.
    4.  **Sampling (Resolution Loss):** Performs FFT cropping. This is the physically correct way to
        simulate "Low Resolution." MRI resolution is defined by how far out in K-space we sample (k-max).
        Cropping the high frequencies in K-space is exactly what happens when a scanner acquires a lower matrix size.
    5.  **Thermal Noise:** Adds Rician/Gaussian noise to simulate electronic noise in the receive coils.
    """

    def __init__(
        self,
        volume_res: List[float],
        target_res: List[float],
        output_shape: List[int] = None,  # Make optional
        prob_motion: float = 0.2,
        prob_spike: float = 0.1,
        prob_aliasing: float = 0.1,
        prob_noise: float = 0.95,
        noise_std: float = 0.05,
        motion_intensity: float = 1.5,
        spike_intensity: float = 0.04,
        upsample_mode: str = "trilinear",
        preserve_input_shape: bool = False,
        enable_obliqueness: bool = False,
        prob_obliqueness: float = 0.5,
        obliqueness_range: float = 15.0,
        slice_sampling: str = "legacy_fft",
        slice_psf: str = "legacy_trapezoid",
        source_psf_fwhm_mm: Optional[float] = None,
    ):
        super().__init__()
        if slice_sampling not in SLICE_SAMPLING_MODES:
            raise ValueError(f"slice_sampling must be one of {SLICE_SAMPLING_MODES}, "
                             f"got {slice_sampling!r}")
        self.slice_sampling = slice_sampling
        self.slice_psf = slice_psf
        self.volume_res = torch.tensor(volume_res, dtype=torch.float32)
        self.target_res = torch.tensor(target_res, dtype=torch.float32)
        self.output_shape = output_shape
        self.prob_motion = prob_motion
        self.prob_spike = prob_spike
        self.prob_aliasing = prob_aliasing
        self.prob_noise = prob_noise
        self.noise_std = noise_std
        self.motion_intensity = motion_intensity
        self.spike_intensity = spike_intensity
        self.upsample_mode = upsample_mode
        self.preserve_input_shape = preserve_input_shape
        self.enable_obliqueness = enable_obliqueness
        self.prob_obliqueness = prob_obliqueness
        self.obliqueness_range = obliqueness_range
        self.physics_engine = SliceProfilePhysics(profile_type='trapezoid', edge_width=0.1,
                                                  slice_psf=slice_psf,
                                                  source_psf_fwhm_mm=source_psf_fwhm_mm)

    def _acquisition_record(self, lr_affine, axis, thickness, count):
        """Simulation metadata: the spacing actually sampled (from the LR affine, so the
        legacy FFT's rounding shows) and the slice-profile width, recorded separately."""
        record = {
            "slice_axis": axis,
            "slice_sampling": self.slice_sampling,
            "slice_psf": self.slice_psf,
            "num_slices": int(count),
            "sampled_spacing_mm": float(torch.linalg.norm(lr_affine[:3, axis])),
            "slice_thickness_mm": float(thickness[axis]),
        }
        if self.slice_psf == "residual_gaussian":
            engine = self.physics_engine
            record["source_psf_fwhm_mm"] = float(engine.source_psf_fwhm_mm)
            record["added_sigma_mm"] = engine.residual_sigma_mm(thickness[axis])
        return record

    def forward(
        self,
        image: torch.Tensor,
        acquisition_res: torch.Tensor,
        thickness: Optional[torch.Tensor] = None,
        enable_motion: Optional[torch.Tensor] = None,
        enable_spike: Optional[torch.Tensor] = None,
        enable_aliasing: Optional[torch.Tensor] = None,
        enable_noise: Optional[torch.Tensor] = None,
        motion_axis: Optional[torch.Tensor] = None,
        aliasing_axis: Optional[torch.Tensor] = None,
        return_intermediate: bool = False,
        fov_drop_decision: Optional[torch.Tensor] = None,
        fov_keep_fraction: Optional[torch.Tensor] = None,
        fov_force_both_sides: bool = True,
        slice_axis: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Apply MRI artifact simulation.

        Args:
            image: Input volume (B, C, D, H, W)
            acquisition_res: Resolution per batch (B, 3) or (3,)
            thickness: Slice thickness per batch (B, 3) or (3,)
            enable_motion: Pre-sampled bool mask (B,) for motion artifacts
            enable_spike: Pre-sampled bool mask (B,) for spike artifacts
            enable_aliasing: Pre-sampled bool mask (B,) for aliasing
            enable_noise: Pre-sampled bool mask (B,) for noise
            motion_axis: Pre-sampled axis (B,) for motion direction
            aliasing_axis: Pre-sampled axis (B,) for aliasing direction
            fov_drop_decision: Per-batch bool (B,) — True to apply FOV drop.
            fov_keep_fraction: Per-batch float (B,) — fraction of slices to keep.
            fov_force_both_sides: Drop from both ends of the through-plane axis.
            slice_axis: Known slice axis of this stack (0, 1 or 2). ``None`` keeps the
                legacy behaviour (axis inferred as the coarsest one). Required, together
                with ``thickness``, for physical sampling or the residual Gaussian PSF.
                ``acquisition_res`` along it is the slice spacing (centre to centre) and
                ``thickness`` the slice-profile width.

        Returns:
            Tuple of (simulated_lr, fov_masks) where fov_masks (B, 1, D, H, W) marks
            missing voxels (1) vs valid voxels (0). If return_intermediate=True,
            returns (simulated_lr, true_lr, fov_masks).
        """
        batch_size = image.shape[0]
        device = image.device
        outputs = []
        fov_mask_outputs = []
        true_lr_outputs = [] if return_intermediate else None
        # Per batch element, how the true LR stack was sampled from the HR grid (None if
        # it was not downsampled); read by utils/create_ssl_subjects.py.
        self.last_geometry = []
        legacy = slice_axis is None
        if legacy and (self.slice_sampling != "legacy_fft"
                       or self.slice_psf != "legacy_trapezoid"):
            raise ValueError("physical sampling / residual PSF need an explicit slice_axis")
        if not legacy and thickness is None:
            raise ValueError("pass thickness explicitly with slice_axis (spacing is not "
                             "substituted for it)")

        for b in range(batch_size):
            img = image[b]  # (C, D, H, W)
            original_input_shape = img.shape[1:]  # Store original spatial shape (D, H, W)
            geometry = None
            acq_res = acquisition_res[b] if acquisition_res.ndim > 1 else acquisition_res
            acq_res = acq_res.to(device)

            if thickness is not None:
                thk = thickness[b] if thickness.ndim > 1 else thickness
                thk = thk.to(device)
            else:
                thk = acq_res

            # --- STEP 0: Obliqueness ---
            # An oblique stack is simulated in its own frame: the HR volume is resampled
            # once onto a rotated HR-resolution grid (same shape, rotated about the volume
            # centre), and steps 1-4 then blur and down-sample along that grid's axes, so
            # the slice profile follows the stack's own slice normal. `frame_affine` maps
            # working-grid voxels to the HR world frame (identity rotation if not oblique).
            vol_res = self.volume_res.to(device)
            hr_affine = torch.diag(
                torch.tensor([vol_res[0], vol_res[1], vol_res[2], 1.0], device=device)
            )
            frame_affine = hr_affine
            frame_support = None
            if legacy:
                downsampled = bool(((acq_res / vol_res).max() > 1.1).item())
            else:
                downsampled = float(acq_res[slice_axis] / vol_res[slice_axis]) > 1.1
            if (
                self.enable_obliqueness
                and downsampled
                and self.obliqueness_range > 0
                and torch.rand(1).item() < self.prob_obliqueness
            ):
                max_rad = self.obliqueness_range * math.pi / 180.0
                angles = [
                    torch.empty(1, device=device).uniform_(-max_rad, max_rad).item()
                    for _ in range(3)
                ]
                rotation = euler_to_rotation_matrix(*angles, device=device).to(hr_affine)
                centre = hr_affine[:3, :3] @ torch.tensor(
                    [(s - 1) / 2.0 for s in original_input_shape], device=device
                ) + hr_affine[:3, 3]
                frame_affine = hr_affine.clone()
                frame_affine[:3, :3] = rotation @ hr_affine[:3, :3]
                frame_affine[:3, 3] = rotation @ (hr_affine[:3, 3] - centre) + centre
                shape = tuple(original_input_shape)
                # 1 where the rotated grid lies inside the HR volume
                # A plain tensor, like the axis-aligned path's support (ones_like would
                # inherit MetaTensor from img and break collation of mixed batches).
                frame_support = affine_resample_3d(
                    torch.ones(1, *shape, device=device, dtype=img.dtype),
                    hr_affine, frame_affine, shape, mode="nearest",
                )
                img = affine_resample_3d(img, hr_affine, frame_affine, shape, mode="bilinear")

            # --- STEP 1: PSF Blurring (Slice Profile / Partial Volume) ---
            img = self.physics_engine(
                img,
                resolution=self.volume_res.to(device), # Current HR resolution
                thickness=thk, # Target slice thickness
                slice_axis=slice_axis,
            )

            # --- STEP 2: K-Space Artifacts (Motion / Spike) ---
            # Use pre-sampled decisions if provided, otherwise sample randomly
            if enable_motion is not None:
                should_apply_motion = enable_motion[b].item()
            else:
                should_apply_motion = torch.rand(1).item() < self.prob_motion

            if should_apply_motion:
                if motion_axis is not None:
                    axis = motion_axis[b].item()
                else:
                    axis = torch.randint(0, 3, (1,)).item()
                img = apply_kspace_motion_ghosting(img, axis=axis, intensity=self.motion_intensity)

            if enable_spike is not None:
                should_apply_spike = enable_spike[b].item()
            else:
                should_apply_spike = torch.rand(1).item() < self.prob_spike

            if should_apply_spike:
                img = apply_kspace_spike(img, intensity=self.spike_intensity)

            # --- STEP 3: Aliasing ---
            if enable_aliasing is not None:
                should_apply_aliasing = enable_aliasing[b].item()
            else:
                should_apply_aliasing = torch.rand(1).item() < self.prob_aliasing

            if should_apply_aliasing:
                if aliasing_axis is not None:
                    axis = aliasing_axis[b].item()
                else:
                    axis = torch.randint(0, 3, (1,)).item()
                img = apply_aliasing(img, axis=axis, fold_pct=0.15)

            # --- STEP 4: Resolution Reduction (FFT Downsample) ---
            factors = acq_res / self.volume_res.to(device)
            downsample_axis = torch.argmax(factors).item() if legacy else slice_axis
            factor = factors[downsample_axis].item()

            true_lr_img = None
            if factor > 1.1:
                if self.slice_sampling == "physical":
                    # Sample the blurred acquisition-frame volume at the slice centres;
                    # the same LR affine drives the native output, the resampling back
                    # to the network grid and the FOV mask.
                    img, lr_affine = sample_slices(img, frame_affine, downsample_axis,
                                                   float(acq_res[downsample_axis]))
                else:
                    img, lr_affine = fft_crop_slices(img, frame_affine, downsample_axis,
                                                     factor)
                geometry = {"axis": downsample_axis, "affine": lr_affine.cpu(),
                            "hr_affine": hr_affine.cpu(), "oblique": frame_support is not None}
                if not legacy:
                    geometry.update(self._acquisition_record(lr_affine, downsample_axis,
                                                             thk, img.shape[downsample_axis + 1]))

                support_mask = torch.ones(1, *img.shape[1:], device=device)

                # FOV slice drop at native LR resolution
                if (
                    fov_drop_decision is not None
                    and fov_drop_decision[b].item()
                    and fov_keep_fraction is not None
                ):
                    keep_frac = fov_keep_fraction[b].item()
                    drop_from_start = (
                        None
                        if fov_force_both_sides
                        else bool(torch.rand(1).item() < 0.5)
                    )
                    img = _apply_fov_slice_drop(
                        img,
                        downsample_axis,
                        keep_frac,
                        fov_force_both_sides,
                        drop_from_start=drop_from_start,
                    )
                    support_mask = _apply_fov_slice_drop(
                        support_mask,
                        downsample_axis,
                        keep_frac,
                        fov_force_both_sides,
                        drop_from_start=drop_from_start,
                    )

                # Determine target shape based on configuration
                if self.preserve_input_shape:
                    target_shape = original_input_shape
                elif self.output_shape is not None:
                    target_shape = self.output_shape
                else:
                    target_shape = original_input_shape

                if self.enable_obliqueness or self.slice_sampling == "physical":
                    # --- Affine-based resampling path ---
                    if frame_support is not None:
                        # Rotated-grid voxels outside the HR volume carry no signal.
                        support_mask = support_mask * affine_resample_3d(
                            frame_support, frame_affine, lr_affine,
                            tuple(img.shape[1:]), mode="nearest",
                        )
                    if return_intermediate:
                        true_lr_img = img.clone()
                    # Register the LR stack to the HR grid where its samples actually are.
                    img, fov_mask = resample_with_fov_mask(
                        img, lr_affine, hr_affine,
                        tuple(target_shape), mode="bilinear",
                        support_mask=support_mask,
                    )
                else:
                    # --- Existing F.interpolate path ---
                    # Capture true LR if requested (before upsample)
                    if return_intermediate:
                        true_lr_img = img.clone()

                    # Upsample image if target_shape is specified and differs
                    if list(img.shape[1:]) != list(target_shape):
                        # trilinear matches native.py's resampling and prepare4test.py's
                        # MONAI Spacing, so the model sees the same interpolator in
                        # training, self-supervision and inference. `align_corners` is
                        # only accepted by the interpolating modes.
                        kwargs = ({} if self.upsample_mode == "nearest"
                                  else {"align_corners": True})
                        img = torch.nn.functional.interpolate(
                            img.unsqueeze(0),
                            size=target_shape,
                            mode=self.upsample_mode,
                            **kwargs,
                        ).squeeze(0)

                    if list(support_mask.shape[1:]) != list(target_shape):
                        support_mask = torch.nn.functional.interpolate(
                            support_mask.unsqueeze(0),
                            size=target_shape,
                            mode="nearest",
                        ).squeeze(0)

                    fov_mask = 1.0 - support_mask

            else:
                fov_mask = torch.zeros(1, *img.shape[1:], device=device)
            fov_mask_outputs.append(fov_mask.unsqueeze(0))
            self.last_geometry.append(geometry)

            # Store true LR output if capturing intermediates
            if return_intermediate:
                if true_lr_img is not None:
                    true_lr_outputs.append(true_lr_img.unsqueeze(0))
                else:
                    # No downsampling occurred, use current img
                    true_lr_outputs.append(img.clone().unsqueeze(0))

            # --- STEP 5: Noise ---
            if enable_noise is not None:
                should_apply_noise = enable_noise[b].item()
            else:
                should_apply_noise = self.prob_noise > 0 and torch.rand(1).item() < self.prob_noise

            if should_apply_noise:
                n1 = torch.randn_like(img) * self.noise_std
                n2 = torch.randn_like(img) * self.noise_std
                img = torch.sqrt((img + n1)**2 + n2**2)

            outputs.append(img.unsqueeze(0))

        final_output = torch.cat(outputs, dim=0)
        fov_masks = torch.cat(fov_mask_outputs, dim=0)

        if return_intermediate:
            true_lr_output = torch.cat(true_lr_outputs, dim=0)
            return final_output, true_lr_output, fov_masks
        else:
            return final_output, fov_masks


class HRLRDataGenerator:
    """
    Domain randomization pipeline using frequency-domain downsampling.

    This is an alternative to the spatial-domain approach in data.py.
    Uses FFT-based k-space cropping for more realistic MRI simulation.

    Args:
        atlas_res: Resolution of input HR images in mm [x, y, z]
        target_res: Target output resolution in mm [x, y, z]
        output_shape: Output spatial shape [D, H, W]
        min_resolution: Minimum (highest quality) resolution [x, y, z]
        max_res_aniso: Maximum anisotropic resolution [x, y, z]
        randomise_res: If True, randomize acquisition resolution
        apply_intensity_aug: If True, apply intensity augmentation to LR
        clip_to_unit_range: If True, clip outputs to [0, 1] range
        orientation_dropout_prob: Probability of applying orientation dropout (0.0-1.0).
                                 When applied, randomly drops 1-2 orientations to simulate
                                 missing views during inference. Default: 0.0 (no dropout)
        min_orientations: Minimum number of orientations to keep after dropout (1-3).
                         Default: 1 (allows training with single views)
        drop_orientations: Specific orientations to drop (0=Axial, 1=Coronal, 2=Sagittal).
                          If specified, these orientations will ALWAYS be dropped (deterministic).
                          Mutually exclusive with random orientation_dropout_prob. Default: None
    """

    def __init__(
        self,
        atlas_res: list = [1.0, 1.0, 1.0],
        target_res: list = [1.0, 1.0, 1.0],
        output_shape: list = None,  
        # Probabilities
        prob_motion: float = 0.2,
        prob_spike: float = 0.05,
        prob_aliasing: float = 0.1,
        prob_bias_field: float = 0.5,
        prob_noise: float = 0.8,
        fov_augmentation_prob: float = 0.7,
        # Resolution simulation
        min_resolution: list = [1.0, 1.0, 1.0],
        max_res_aniso: list = [9.0, 9.0, 9.0],
        randomise_res: bool = True,
        # Toggles
        apply_intensity_aug: bool = True,
        clip_to_unit_range: bool = True,
        # Orientation dropout
        orientation_dropout_prob: float = 0.0,
        min_orientations: int = 1,
        drop_orientations: list = None,
        # Interpolation mode
        upsample_mode: str = "trilinear",
        preserve_input_shape: bool = False,
        # LR stack saving
        return_intermediate: bool = True,
        # Motion
        motion_intensity: float = 0.5,
        # Obliqueness
        enable_obliqueness: bool = False,
        prob_obliqueness: float = 0.5,
        obliqueness_range: float = 15.0,
        # Acquisition model (defaults reproduce the original simulator)
        slice_spacing_mode: str = "tied",
        slice_thickness_range: Optional[List[float]] = None,
        slice_spacing_range: Optional[List[float]] = None,
        allow_slice_overlap: bool = False,
        slice_sampling: str = "legacy_fft",
        slice_psf: str = "legacy_trapezoid",
        source_psf_fwhm_mm: Optional[float] = None,
    ):
        self.atlas_res = atlas_res
        self.target_res = target_res
        self.output_shape = output_shape
        self.randomise_res = randomise_res
        self.apply_intensity_aug = apply_intensity_aug
        self.clip_to_unit_range = clip_to_unit_range

        self.prob_bias_field = prob_bias_field
        self.fov_augmentation_prob = fov_augmentation_prob
        self.upsample_mode = upsample_mode
        self.preserve_input_shape = preserve_input_shape  
        self.return_intermediate = return_intermediate

        # Orientation dropout parameters
        self.orientation_dropout_prob = orientation_dropout_prob
        self.min_orientations = max(1, min(min_orientations, 3))  # Clamp to [1, 3]
        self.drop_orientations = drop_orientations

        # Validate drop_orientations if specified
        if self.drop_orientations is not None:
            if len(self.drop_orientations) >= 3:
                raise ValueError("Cannot drop all orientations. Must keep at least one.")
            if any(idx not in [0, 1, 2] for idx in self.drop_orientations):
                raise ValueError("drop_orientations must contain indices 0, 1, or 2")

        # Slice spacing (centre to centre) vs thickness (slice-profile width)
        if slice_spacing_mode not in SLICE_SPACING_MODES:
            raise ValueError(f"slice_spacing_mode must be one of {SLICE_SPACING_MODES}, "
                             f"got {slice_spacing_mode!r}")
        self.slice_spacing_mode = slice_spacing_mode
        self.allow_slice_overlap = allow_slice_overlap
        if slice_spacing_mode == "independent":
            default = [min(min_resolution), max(max_res_aniso)]
            self.slice_thickness_range = self._check_range(
                slice_thickness_range or default, "slice_thickness_range")
            self.slice_spacing_range = self._check_range(
                slice_spacing_range or default, "slice_spacing_range")
            if not allow_slice_overlap and self.slice_spacing_range[1] < self.slice_thickness_range[1]:
                raise ValueError(
                    "non-overlapping slices need max spacing >= max thickness "
                    f"(spacing {self.slice_spacing_range}, thickness "
                    f"{self.slice_thickness_range}); pass allow_slice_overlap to permit gaps < 0")
        elif slice_thickness_range is not None or slice_spacing_range is not None:
            raise ValueError("slice_thickness_range / slice_spacing_range need "
                             "slice_spacing_mode='independent'")
        # Any non-default option takes the explicit-slice-axis path.
        self.explicit_slice_axis = (slice_spacing_mode != "tied"
                                    or slice_sampling != "legacy_fft"
                                    or slice_psf != "legacy_trapezoid")

        # 1. Resolution Sampler
        if randomise_res:
            self.res_sampler = SampleResolution(
                min_resolution=min_resolution,
                max_res_iso=None,
                max_res_aniso=max_res_aniso,
                prob_iso=0.0, 
                prob_min=0.05,
                return_thickness=True,
            )

        # 2. Bias Field
        self.bias = BiasFieldCorruption(
            bias_field_std=0.3, bias_scale=0.025, prob=1.0 
        )

        # 3. Intensity Augmentation
        if apply_intensity_aug:
            # Note: Gamma is applied to normalized data, which works fine for [0,1]
            self.intensity_aug = IntensityAugmentation(
                clip=False, # Don't clip here, we handle it globally
                gamma_std=0.5, 
                channel_wise=False, 
                prob_gamma=0.5
            )

        # 4. MRI Physics Simulator
        self.artifact_simulator = MRIArtifactSimulator(
            volume_res=atlas_res,
            target_res=target_res,
            output_shape=output_shape,
            prob_motion=prob_motion,
            prob_spike=prob_spike,
            prob_aliasing=prob_aliasing,
            prob_noise=prob_noise,
            noise_std=0.02,
            motion_intensity=motion_intensity,
            upsample_mode=upsample_mode,
            preserve_input_shape=preserve_input_shape,
            enable_obliqueness=enable_obliqueness,
            prob_obliqueness=prob_obliqueness,
            obliqueness_range=obliqueness_range,
            slice_sampling=slice_sampling,
            slice_psf=slice_psf,
            source_psf_fwhm_mm=source_psf_fwhm_mm,
        )

        # Normalization helper
        # We only use this ONCE on the HR image
        self.normalizer = ScaleIntensityRangePercentiles(
            lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
        )

        # FOV drop config (applied inside the simulator at native LR resolution)
        self.fov_min_keep = 0.40
        self.fov_max_keep = 0.70
        self.fov_force_both_sides = True

    @staticmethod
    def _check_range(values, name):
        values = [float(v) for v in values]
        if len(values) != 2 or not (0 < values[0] <= values[1]):
            raise ValueError(f"{name} must be [min, max] in mm with 0 < min <= max, got {values}")
        return values

    def _sample_spacing_thickness(self, device):
        """One (spacing, thickness) pair in mm for the independent mode.

        Thickness is drawn from its range; spacing from its range, raised to at least the
        thickness unless overlap is allowed. Equal endpoints give a fixed pair. Without
        ``randomise_res`` the upper endpoints are used (as the tied mode does).
        """
        t_lo, t_hi = self.slice_thickness_range
        s_lo, s_hi = self.slice_spacing_range
        if not self.randomise_res:
            return s_hi, t_hi
        thickness = t_lo + torch.rand(1, device=device).item() * (t_hi - t_lo)
        if not self.allow_slice_overlap:
            s_lo = max(s_lo, thickness)
        spacing = s_lo + torch.rand(1, device=device).item() * (s_hi - s_lo)
        return spacing, thickness

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        """Normalize image to [0, 1] range using percentile scaling."""
        return self.normalizer(image)

    def _create_orientation_mask(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Create orientation mask for dropout (simulating missing views).

        Two modes:
        1. Deterministic: If drop_orientations is specified, always drop those indices
        2. Random: If orientation_dropout_prob > 0, randomly drop orientations

        Args:
            batch_size: Number of volumes in batch
            device: Device to create tensors on

        Returns:
            Boolean mask of shape (batch_size, 3) where True indicates orientation is present.
            Always ensures at least one orientation is present per sample.
        """
        # Start with all orientations present
        mask = torch.ones(batch_size, 3, dtype=torch.bool, device=device)

        # Mode 1: Deterministic dropout (takes precedence)
        if self.drop_orientations is not None and len(self.drop_orientations) > 0:
            for idx in self.drop_orientations:
                mask[:, idx] = False
            return mask

        # Mode 2: Random dropout (existing behavior)
        if self.orientation_dropout_prob > 0.0:
            for b in range(batch_size):
                # Decide whether to apply dropout for this sample
                if torch.rand(1).item() < self.orientation_dropout_prob:
                    # Randomly select how many orientations to keep
                    # Keep between min_orientations and 3
                    num_keep = torch.randint(
                        self.min_orientations,
                        4,  # Upper bound is exclusive, so this gives [min_orientations, 3]
                        (1,)
                    ).item()

                    if num_keep < 3:
                        # Randomly select which orientations to keep
                        indices = torch.randperm(3)[:num_keep]
                        mask[b, :] = False
                        mask[b, indices] = True

        return mask

    def _compute_fov_drop_decisions(
        self, batch_size: int, device: torch.device
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Pre-compute per-stack FOV drop decisions with coverage guarantee.

        Returns:
            Tuple of (drop_decisions, keep_fractions), each a list of
            3 tensors of shape (batch_size,).
        """
        per_batch_decisions = []
        per_batch_fractions = []

        for b in range(batch_size):
            decisions = [
                torch.rand(1).item() < self.fov_augmentation_prob
                for _ in range(3)
            ]
            # Coverage guarantee: if all would drop, keep one
            if all(decisions):
                keep_idx = torch.randint(0, 3, (1,)).item()
                decisions[keep_idx] = False

            fractions = []
            for d in decisions:
                if d:
                    frac = (
                        torch.rand(1).item()
                        * (self.fov_max_keep - self.fov_min_keep)
                        + self.fov_min_keep
                    )
                else:
                    frac = 1.0
                fractions.append(frac)

            per_batch_decisions.append(decisions)
            per_batch_fractions.append(fractions)

        # Transpose: per-batch lists → per-stack tensors
        drop_decisions = []
        keep_fractions = []
        for s in range(3):
            drop_decisions.append(
                torch.tensor([per_batch_decisions[b][s] for b in range(batch_size)],
                             dtype=torch.bool, device=device)
            )
            keep_fractions.append(
                torch.tensor([per_batch_fractions[b][s] for b in range(batch_size)],
                             dtype=torch.float32, device=device)
            )

        return drop_decisions, keep_fractions

    def _create_orthogonal_resolutions(
        self,
        batch_size: int,
        device: torch.device
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Create three orthogonal anisotropic resolution configurations.

        For MRI thick-slice acquisition, we sample:
        - high_res (in-plane, isotropic across 2 axes)
        - low_res (through-plane, anisotropic along 1 axis)

        Each stack has 2 high-res axes (in-plane) and 1 low-res axis (through-plane):
        - Stack 0 (Axial): [high, high, low] - through-plane is S (axis 2)
        - Stack 1 (Coronal): [high, low, high] - through-plane is A (axis 1)
        - Stack 2 (Sagittal): [low, high, high] - through-plane is R (axis 0)

        After RAS orientation:
          Axis 0 = R (Right-Left)      → Sagittal slices stack here
          Axis 1 = A (Anterior-Post.)  → Coronal slices stack here
          Axis 2 = S (Superior-Inf.)   → Axial slices stack here

        Args:
            batch_size: Number of volumes in batch
            device: Device to create tensors on

        Returns:
            Tuple of (resolutions_list, thickness_list), each containing 3 tensors
            of shape (batch_size, 3) for the three orthogonal stacks
        """
        # Handle min_res - could be tensor or list
        if hasattr(self, 'res_sampler'):
            min_res_value = self.res_sampler.min_res
            if isinstance(min_res_value, torch.Tensor):
                min_res = min_res_value.detach().clone().to(device)
            else:
                min_res = torch.tensor(min_res_value, device=device)
        else:
            min_res = torch.tensor([1.0, 1.0, 1.0], device=device)

        # Handle max_res - could be tensor or list
        if hasattr(self, 'res_sampler'):
            max_res_value = self.res_sampler.max_res_aniso
            if isinstance(max_res_value, torch.Tensor):
                max_res = max_res_value.detach().clone().to(device)
            else:
                max_res = torch.tensor(max_res_value, device=device)
        else:
            max_res = torch.tensor([9.0, 9.0, 9.0], device=device)

        # Use min of min_res as the high resolution (isotropic in-plane)
        high_res_value = min_res.min().item()

        if self.slice_spacing_mode == "independent":
            # resolutions carry the slice spacing, thicknesses the slice-profile width
            pairs = [self._sample_spacing_thickness(device) for _ in range(batch_size)]
            resolutions, thicknesses = [], []
            for stack_idx in range(3):
                axis = STACK_SLICE_AXIS[stack_idx]
                res = torch.full((batch_size, 3), high_res_value, device=device)
                thick = res.clone()
                for b, (spacing, thickness) in enumerate(pairs):
                    res[b, axis] = spacing
                    thick[b, axis] = thickness
                resolutions.append(res)
                thicknesses.append(thick)
            return resolutions, thicknesses

        # Sample low resolution (through-plane) ONCE per patient
        low_res_samples = []
        for b in range(batch_size):
            if self.randomise_res:
                # Sample from range [high_res_value, max(max_res)]
                low_res = torch.rand(1, device=device).item() * \
                         (max_res.max() - high_res_value) + high_res_value
            else:
                low_res = max_res.max().item()
            low_res_samples.append(low_res)

        # Mapping stack index to through-plane axis (after RAS orientation)
        # Stack 0 (Axial) → through-plane is axis 2 (S)
        # Stack 1 (Coronal) → through-plane is axis 1 (A)
        # Stack 2 (Sagittal) → through-plane is axis 0 (R)
        stack_to_through_plane = [2, 1, 0]

        resolutions = []
        thicknesses = []

        for stack_idx in range(3):
            through_plane_axis = stack_to_through_plane[stack_idx]

            res_batch = []
            thick_batch = []

            for b in range(batch_size):
                low_res = low_res_samples[b]  # Use same low_res for this patient across all stacks

                res = torch.zeros(3, device=device)
                thick = torch.zeros(3, device=device)

                for axis in range(3):
                    if axis == through_plane_axis:
                        # Through-plane: LOW resolution (thick slices)
                        res[axis] = low_res
                        thick[axis] = low_res
                    else:
                        # In-plane: HIGH resolution (sharp images)
                        res[axis] = high_res_value
                        thick[axis] = high_res_value

                res_batch.append(res)
                thick_batch.append(thick)

            resolutions.append(torch.stack(res_batch, dim=0))  # (batch_size, 3)
            thicknesses.append(torch.stack(thick_batch, dim=0))  # (batch_size, 3)

        return resolutions, thicknesses

    @staticmethod
    def _normalize_lr_volume(lr_b: torch.Tensor) -> torch.Tensor:
        """Soft-clip and min-max normalize a single LR volume to [0, 1]."""
        low = _quantile(lr_b, 0.005)
        high = _quantile(lr_b, 0.995)
        lr_b = torch.clamp(lr_b, low, high)
        min_val = lr_b.min()
        max_val = lr_b.max()
        return (lr_b - min_val) / (max_val - min_val + 1e-8)

    @torch.no_grad()
    def generate_paired_data(
        self,
        hr_images: torch.Tensor,
        return_resolution: bool = False,
        return_intermediate: bool = False,
        sample_info: Optional[Dict] = None,
    ):
        """
        Generate paired LR-HR training data with three orthogonal LR stacks.

        Creates three low-resolution stacks from each high-resolution volume.
        Input is assumed to be RAS-oriented (from Orientationd transform).

        After RAS orientation:
          Axis 0 = R (Right-Left)      → Sagittal slices stack here
          Axis 1 = A (Anterior-Post.)  → Coronal slices stack here
          Axis 2 = S (Superior-Inf.)   → Axial slices stack here

        Each stack simulates thick-slice MRI with 2 in-plane high-res axes and 1 through-plane low-res axis:
        - Stack 0 (Axial): High-res in R,A (axes 0,1), Low-res in S (axis 2)
        - Stack 1 (Coronal): High-res in R,S (axes 0,2), Low-res in A (axis 1)
        - Stack 2 (Sagittal): High-res in A,S (axes 1,2), Low-res in R (axis 0)

        Args:
            hr_images: High-resolution input images (B, C, D, H, W) in RAS orientation
            return_resolution: If True, also return resolution and thickness info

        Returns:
            If return_resolution=False:
                (lr_stack_list, hr_augmented, orientation_mask)
                where lr_stack_list contains 3 LR volumes and orientation_mask is (B, 3)
            If return_resolution=True:
                (lr_stack_list, hr_augmented, resolutions, thicknesses, orientation_mask)
        """
        batch_size = hr_images.shape[0]
        device = hr_images.device

        # === STEP 1: NORMALIZE HR TO FIXED TARGET DOMAIN ===
        hr_augmented = self._normalize_image(hr_images)

        # Compute HR normalization stats for consistent LR normalization
        hr_norm_stats = []
        for b in range(batch_size):
            hr_b = hr_augmented[b]
            low = _quantile(hr_b, 0.005)
            high = _quantile(hr_b, 0.995)
            hr_norm_stats.append((low, high))

        # === STEP 2: CREATE THREE ORTHOGONAL LR STACKS ===
        # Generate resolution configurations for three orthogonal orientations
        resolutions, thicknesses = self._create_orthogonal_resolutions(batch_size, device)

        # === STEP 3: PRE-SAMPLE ARTIFACT DECISIONS (ONCE PER PATIENT) ===
        # These will be applied consistently across all 3 orthogonal stacks

        # A. Bias field corruption - sample per patient
        apply_bias_field = torch.rand(batch_size, device=device) < self.prob_bias_field

        # B. Intensity augmentation - apply to all if enabled
        apply_intensity_aug = self.apply_intensity_aug

        # C. Physics simulation artifacts - sample per patient
        apply_motion = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_motion
        apply_spike = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_spike
        apply_aliasing = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_aliasing
        apply_noise = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_noise

        # Sample random axes for motion and aliasing (same for all stacks per patient)
        motion_axis = torch.randint(0, 3, (batch_size,), device=device)
        aliasing_axis = torch.randint(0, 3, (batch_size,), device=device)

        # === STEP 4: APPLY DEGRADATIONS ONCE (SHARED ACROSS ALL STACKS) ===

        # A. Bias Field (Multiplicative shading) - apply per-volume with pre-sampled decisions
        hr_degraded = hr_augmented.clone()
        for b in range(batch_size):
            if apply_bias_field[b]:
                hr_degraded[b:b+1] = self.bias(hr_degraded[b:b+1])

        # B. Intensity Augmentation (Gamma) - apply per-volume if enabled
        if apply_intensity_aug:
            for b in range(batch_size):
                hr_degraded[b:b+1] = self.intensity_aug(hr_degraded[b:b+1])

        # Pre-compute FOV drop decisions with coverage guarantee
        fov_drop_decisions, fov_keep_fractions = self._compute_fov_drop_decisions(
            batch_size, device
        )

        lr_stacks = []
        true_lr_stacks = []
        fov_masks = []
        # last_geometry[stack][b]: see MRIArtifactSimulator.last_geometry
        self.last_geometry = []

        for stack_idx in range(3):
            lr_images = hr_degraded.clone()

            # C. Physics Simulation (PSF, downsampling, noise, motion, aliasing, FOV drop)
            resolution = resolutions[stack_idx]
            thickness = thicknesses[stack_idx]

            result = self.artifact_simulator(
                lr_images,
                resolution,
                thickness,
                enable_motion=apply_motion,
                enable_spike=apply_spike,
                enable_aliasing=apply_aliasing,
                enable_noise=apply_noise,
                motion_axis=motion_axis,
                aliasing_axis=aliasing_axis,
                return_intermediate=return_intermediate,
                fov_drop_decision=fov_drop_decisions[stack_idx],
                fov_keep_fraction=fov_keep_fractions[stack_idx],
                fov_force_both_sides=self.fov_force_both_sides,
                slice_axis=STACK_SLICE_AXIS[stack_idx] if self.explicit_slice_axis else None,
            )
            if return_intermediate:
                lr_images, true_lr_images, stack_fov_masks = result
            else:
                lr_images, stack_fov_masks = result
            fov_masks.append(stack_fov_masks)
            self.last_geometry.append(self.artifact_simulator.last_geometry)

            # === STEP 5: REALISTIC LR INTENSITY NORMALIZATION ===
            if self.clip_to_unit_range:
                lr_norm = []
                for b in range(batch_size):
                    lr_b = lr_images[b:b+1]
                    low, high = hr_norm_stats[b]
                    lr_b = torch.clamp(lr_b, low, high)
                    lr_b = (lr_b - low) / (high - low + 1e-8)
                    lr_norm.append(lr_b)
                lr_images = torch.cat(lr_norm, dim=0)

                if return_intermediate:
                    true_lr_norm = []
                    for b in range(batch_size):
                        true_lr_b = true_lr_images[b:b+1]
                        low, high = hr_norm_stats[b]
                        true_lr_b = torch.clamp(true_lr_b, low, high)
                        true_lr_b = (true_lr_b - low) / (high - low + 1e-8)
                        true_lr_norm.append(true_lr_b)
                    true_lr_images = torch.cat(true_lr_norm, dim=0)

            lr_stacks.append(lr_images)
            if return_intermediate:
                true_lr_stacks.append(true_lr_images)

        # HR is already normalized by percentiles; clip tiny float drift
        hr_augmented = torch.clamp(hr_augmented, 0.0, 1.0)

        # === STEP 6: CREATE ORIENTATION DROPOUT MASK (if enabled) ===
        orientation_mask = self._create_orientation_mask(batch_size, device)

        if return_resolution and return_intermediate:
            return lr_stacks, true_lr_stacks, hr_augmented, resolutions, thicknesses, orientation_mask, fov_masks
        elif return_resolution:
            return lr_stacks, hr_augmented, resolutions, thicknesses, orientation_mask, fov_masks
        else:
            return lr_stacks, hr_augmented, orientation_mask, fov_masks

    def generate_multi_variation_data(
        self,
        hr_images: torch.Tensor,
        num_variations: int = 2,
        return_resolution: bool = True,
        sample_info: dict = None,
        return_intermediate: bool = False,
    ):
        """
        Generate multiple degradation variations from the same HR volume.

        Normalizes HR once, then applies independent degradation pipelines
        for each variation (different resolutions, artifacts, noise).

        Args:
            hr_images: High-resolution input images (B, C, D, H, W) in RAS orientation
            num_variations: Number of degradation variations to generate
            return_resolution: If True, also return resolution and thickness info
            sample_info: Optional sample metadata
            return_intermediate: If True, also return intermediate LR stacks

        Returns:
            Tuple of:
                all_lr_stacks: List[List[Tensor]] — K variations, each with 3 LR stacks
                hr_augmented: Tensor — shared HR target
                all_resolutions: List[List[Tensor]] — K sets of resolutions
                all_thicknesses: List[List[Tensor]] — K sets of thicknesses
                all_orientation_masks: List[Tensor] — K orientation masks
                all_fov_masks: List[List[Tensor]] — K sets of FOV masks
        """
        batch_size = hr_images.shape[0]
        device = hr_images.device

        # === STEP 1: NORMALIZE HR ONCE (shared across all variations) ===
        hr_augmented = self._normalize_image(hr_images)

        hr_norm_stats = []
        for b in range(batch_size):
            hr_b = hr_augmented[b]
            low = _quantile(hr_b, 0.005)
            high = _quantile(hr_b, 0.995)
            hr_norm_stats.append((low, high))

        all_lr_stacks = []
        all_resolutions = []
        all_thicknesses = []
        all_orientation_masks = []
        all_fov_masks = []

        for _var_idx in range(num_variations):
            # === STEP 2: FRESH RESOLUTION SAMPLING ===
            resolutions, thicknesses = self._create_orthogonal_resolutions(batch_size, device)

            # === STEP 3: FRESH ARTIFACT DECISIONS ===
            apply_bias_field = torch.rand(batch_size, device=device) < self.prob_bias_field
            apply_intensity_aug = self.apply_intensity_aug
            apply_motion = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_motion
            apply_spike = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_spike
            apply_aliasing = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_aliasing
            apply_noise = torch.rand(batch_size, device=device) < self.artifact_simulator.prob_noise
            motion_axis = torch.randint(0, 3, (batch_size,), device=device)
            aliasing_axis = torch.randint(0, 3, (batch_size,), device=device)

            # Pre-compute FOV drop decisions with coverage guarantee
            fov_drop_decisions, fov_keep_fractions = self._compute_fov_drop_decisions(
                batch_size, device
            )

            # === STEP 4: FRESH DEGRADATION ===
            hr_degraded = hr_augmented.clone()
            for b in range(batch_size):
                if apply_bias_field[b]:
                    hr_degraded[b:b+1] = self.bias(hr_degraded[b:b+1])

            if apply_intensity_aug:
                for b in range(batch_size):
                    hr_degraded[b:b+1] = self.intensity_aug(hr_degraded[b:b+1])

            lr_stacks = []
            fov_masks = []

            for stack_idx in range(3):
                lr_images = hr_degraded.clone()
                resolution = resolutions[stack_idx]
                thickness = thicknesses[stack_idx]

                result = self.artifact_simulator(
                    lr_images,
                    resolution,
                    thickness,
                    enable_motion=apply_motion,
                    enable_spike=apply_spike,
                    enable_aliasing=apply_aliasing,
                    enable_noise=apply_noise,
                    motion_axis=motion_axis,
                    aliasing_axis=aliasing_axis,
                    return_intermediate=False,
                    fov_drop_decision=fov_drop_decisions[stack_idx],
                    fov_keep_fraction=fov_keep_fractions[stack_idx],
                    fov_force_both_sides=self.fov_force_both_sides,
                    slice_axis=STACK_SLICE_AXIS[stack_idx] if self.explicit_slice_axis else None,
                )
                lr_images, stack_fov_masks = result
                fov_masks.append(stack_fov_masks)

                if self.clip_to_unit_range:
                    lr_norm = []
                    for b in range(batch_size):
                        lr_b = lr_images[b:b+1]
                        low, high = hr_norm_stats[b]
                        lr_b = torch.clamp(lr_b, low, high)
                        lr_b = (lr_b - low) / (high - low + 1e-8)
                        lr_norm.append(lr_b)
                    lr_images = torch.cat(lr_norm, dim=0)

                lr_stacks.append(lr_images)

            # === STEP 5: ORIENTATION MASK ===
            orientation_mask = self._create_orientation_mask(batch_size, device)

            all_lr_stacks.append(lr_stacks)
            all_resolutions.append(resolutions)
            all_thicknesses.append(thicknesses)
            all_orientation_masks.append(orientation_mask)
            all_fov_masks.append(fov_masks)

        # HR is already normalized; clip tiny float drift
        hr_augmented = torch.clamp(hr_augmented, 0.0, 1.0)

        return (
            all_lr_stacks,
            hr_augmented,
            all_resolutions,
            all_thicknesses,
            all_orientation_masks,
            all_fov_masks,
        )


# --- Dataset Wrappers ---

class GeneratorDataset(torch.utils.data.Dataset):
    """
    Wrapper that applies the HRLRDataGenerator to a base dataset.

    Returns three orthogonal low-resolution stacks for each high-resolution volume:
    - lr_axial: High resolution in depth (D) axis
    - lr_coronal: High resolution in height (H) axis
    - lr_sagittal: High resolution in width (W) axis
    """
    def __init__(
        self,
        base_dataset,
        generator,
        return_resolution,
        balanced_orientation_combos: bool = False,
        num_variations: int = 1,
    ):
        self.base_dataset = base_dataset
        self.generator = generator
        self.return_resolution = return_resolution
        self.balanced_orientation_combos = balanced_orientation_combos
        self.num_variations = num_variations
        self._orientation_combo_schedule = None
        self._epoch = 0
        self._last_built_epoch = None
        self._shared_epoch = None

        if self.balanced_orientation_combos:
            import multiprocessing as mp
            self._shared_epoch = mp.Value("i", 0)
            self._build_orientation_combo_schedule()

    def _build_orientation_combo_schedule(self) -> None:
        import random

        combos = [
            torch.tensor([1, 0, 1], dtype=torch.bool),  # ax+sag
            torch.tensor([1, 1, 0], dtype=torch.bool),  # ax+cor
            torch.tensor([0, 1, 1], dtype=torch.bool),  # cor+sag
            torch.tensor([1, 1, 1], dtype=torch.bool),  # all three
        ]
        total = len(self.base_dataset)
        base_count = total // len(combos)
        remainder = total % len(combos)

        schedule = []
        for combo in combos:
            schedule.extend([combo.clone() for _ in range(base_count)])
        for i in range(remainder):
            schedule.append(combos[i].clone())

        rng = random.Random(self._epoch)
        rng.shuffle(schedule)
        self._orientation_combo_schedule = schedule
        self._last_built_epoch = self._epoch

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        if self._shared_epoch is not None:
            self._shared_epoch.value = epoch
        if self.balanced_orientation_combos:
            self._build_orientation_combo_schedule()

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        if self.balanced_orientation_combos and self._shared_epoch is not None:
            shared_epoch = self._shared_epoch.value
            if self._last_built_epoch != shared_epoch:
                self._epoch = shared_epoch
                self._build_orientation_combo_schedule()
        data = self.base_dataset[idx]
        hr_image = data["image"]

        # Extract volume name from metadata for saving
        sample_info = None
        if hasattr(self.base_dataset, 'data') and idx < len(self.base_dataset.data):
            volume_path = self.base_dataset.data[idx].get("image", "")
            volume_name = Path(volume_path).stem if volume_path else f"sample_{idx}"
            sample_info = {'volume_name': [volume_name]}  # List for batch consistency

        if hr_image.ndim == 3:
            hr_image = hr_image.unsqueeze(0)
        hr_image = hr_image.unsqueeze(0)  # (1, C, D, H, W)

        # Multi-variation mode: generate K degradation variations from the same HR
        if self.num_variations > 1:
            result = self.generator.generate_multi_variation_data(
                hr_image,
                num_variations=self.num_variations,
                return_resolution=True,
                sample_info=sample_info,
            )
            (all_lr_stacks, hr_augmented, all_resolutions, all_thicknesses,
             all_orientation_masks, all_fov_masks) = result

            # Build per-variation tuples, each matching the single-variation format
            variations = []
            for v in range(self.num_variations):
                lr_stacks = all_lr_stacks[v]
                resolutions = all_resolutions[v]
                thicknesses = all_thicknesses[v]
                orientation_mask = all_orientation_masks[v]
                fov_masks_v = all_fov_masks[v]

                if self.balanced_orientation_combos:
                    orientation_mask = self._orientation_combo_schedule[idx]

                variations.append((
                    [stack.squeeze(0) for stack in lr_stacks],
                    [res.squeeze(0) for res in resolutions],
                    [thick.squeeze(0) for thick in thicknesses],
                    orientation_mask.squeeze(0),
                    [mask.squeeze(0) for mask in fov_masks_v],
                ))

            # Return: (variations_list, hr_target)
            # Each variation: (lr_stacks, resolutions, thicknesses, orientation_mask, fov_masks)
            return (variations, hr_augmented.squeeze(0))

        # Single-variation mode (backward compatible)
        result = self.generator.generate_paired_data(
            hr_image,
            return_resolution=self.return_resolution,
            sample_info=sample_info,
        )

        if self.return_resolution:
            lr_stacks, hr_augmented, resolutions, thicknesses, orientation_mask, fov_masks_list = result
            if self.balanced_orientation_combos:
                orientation_mask = self._orientation_combo_schedule[idx]
            return (
                [stack.squeeze(0) for stack in lr_stacks],
                hr_augmented.squeeze(0),
                [res.squeeze(0) for res in resolutions],
                [thick.squeeze(0) for thick in thicknesses],
                orientation_mask.squeeze(0),
                [mask.squeeze(0) for mask in fov_masks_list],
            )
        else:
            lr_stacks, hr_augmented, orientation_mask, fov_masks_list = result
            if self.balanced_orientation_combos:
                orientation_mask = self._orientation_combo_schedule[idx]
            return (
                [stack.squeeze(0) for stack in lr_stacks],
                hr_augmented.squeeze(0),
                orientation_mask.squeeze(0),
                [mask.squeeze(0) for mask in fov_masks_list],
            )


def multi_variation_collate_fn(batch):
    """
    Custom collate for multi-variation data.

    Each sample is (variations_list, hr_target) where variations_list contains
    K tuples of (lr_stacks, resolutions, thicknesses, orientation_mask, fov_masks).

    Returns:
        variations_data: List[K] of (lr_stacks, resolutions, thicknesses, orientation_mask, fov_masks)
            where each tensor is batched along dim 0
        hr_target: (B, C, D, H, W)
    """
    variations_lists, hr_targets = zip(*batch)
    hr_target = torch.stack(hr_targets, dim=0)

    num_variations = len(variations_lists[0])
    batched_variations = []

    for v in range(num_variations):
        # Collect variation v from all samples in the batch
        var_data = [sample[v] for sample in variations_lists]
        # var_data[i] = (lr_stacks, resolutions, thicknesses, orientation_mask, fov_masks)

        # Stack lr_stacks: list of 3, each becomes (B, C, D, H, W)
        lr_stacks = [torch.stack([s[0][orient] for s in var_data], dim=0) for orient in range(3)]
        resolutions = [torch.stack([s[1][orient] for s in var_data], dim=0) for orient in range(3)]
        thicknesses = [torch.stack([s[2][orient] for s in var_data], dim=0) for orient in range(3)]
        orientation_mask = torch.stack([s[3] for s in var_data], dim=0)
        fov_masks = [torch.stack([s[4][orient] for s in var_data], dim=0) for orient in range(3)]

        batched_variations.append((lr_stacks, resolutions, thicknesses, orientation_mask, fov_masks))

    return batched_variations, hr_target


def create_dataset(
    image_paths: List[str],
    generator: HRLRDataGenerator,
    target_shape: Optional[List[int]] = None,
    target_spacing: Optional[List[float]] = None,
    use_cache: bool = False,
    return_resolution: bool = False,
    is_training: bool = True,
    balanced_orientation_combos: bool = False,
    num_variations: int = 1,
):
    """
    Creates the training dataset using HRLRDataGenerator.
    """
    data_dicts = [{"image": img_path} for img_path in image_paths]

    transforms = [
        LoadImaged(keys=["image"], image_only=True),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS", labels=None),
    ]

    if target_spacing is not None:
        transforms.append(Spacingd(keys=["image"], pixdim=target_spacing, mode="bilinear"))

    if target_shape is not None:
        transforms.append(CropForegroundd(keys=["image"], source_key="image"))
        if is_training:
            transforms.append(RandSpatialCropd(keys=["image"], roi_size=target_shape, random_size=False))
            transforms.append(SpatialPadd(keys=["image"], spatial_size=target_shape))
        else:
            transforms.append(CenterSpatialCropd(keys=["image"], roi_size=target_shape))
            transforms.append(SpatialPadd(keys=["image"], spatial_size=target_shape))
    
    if is_training:
        transforms.append(
            RandAffined(
                keys=["image"],
                prob=0.3,                       
                rotate_range=(0.1, 0.1, 0.1),
                scale_range=(0.1, 0.1, 0.1),
                shear_range=None,
                translate_range=(5, 5, 5),     # optional
                mode="bilinear",
                padding_mode="border",
            )
        )
    transforms.append(ToTensord(keys=["image"]))
    transform = Compose(transforms)

    if use_cache:
        dataset = CacheDataset(data=data_dicts, transform=transform, cache_rate=1.0, num_workers=4)
    else:
        dataset = Dataset(data=data_dicts, transform=transform)

    return GeneratorDataset(
        dataset,
        generator,
        return_resolution,
        balanced_orientation_combos=balanced_orientation_combos,
        num_variations=num_variations,
    )
