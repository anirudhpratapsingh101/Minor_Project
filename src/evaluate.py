"""Reconstruction-quality metrics: MSE, PSNR, SSIM, and NCC for 2D & 3D MRIs."""

import numpy as np
from skimage.metrics import (mean_squared_error, peak_signal_noise_ratio,
                             structural_similarity)


def reconstruction_metrics(original: np.ndarray, recon: np.ndarray) -> dict:
    """Compute comprehensive reconstruction quality metrics between original and recon.
    Supports both 2D slices (H, W) and 3D volumes (D, H, W).
    """
    orig_f = original.astype(np.float32)
    recon_f = recon.astype(np.float32)

    mse_val = float(mean_squared_error(orig_f, recon_f))
    psnr_val = float(peak_signal_noise_ratio(orig_f, recon_f, data_range=1.0))

    if orig_f.ndim == 2:
        ssim_val = float(structural_similarity(orig_f, recon_f, data_range=1.0))
    elif orig_f.ndim == 3:
        # Volumetric SSIM (slice-averaged across axial plane)
        ssims = []
        for i in range(orig_f.shape[0]):
            s_orig = orig_f[i]
            s_recon = recon_f[i]
            if s_orig.max() > s_orig.min():
                ssims.append(structural_similarity(s_orig, s_recon, data_range=1.0))
        ssim_val = float(np.mean(ssims)) if ssims else 1.0
    else:
        ssim_val = 1.0

    # Normalized Cross Correlation (NCC)
    orig_norm = orig_f - np.mean(orig_f)
    recon_norm = recon_f - np.mean(recon_f)
    denom = np.sqrt(np.sum(orig_norm ** 2) * np.sum(recon_norm ** 2)) + 1e-8
    ncc_val = float(np.sum(orig_norm * recon_norm) / denom)

    return {
        "mse": round(mse_val, 7),
        "psnr_db": round(psnr_val, 2),
        "ssim": round(ssim_val, 4),
        "ncc": round(ncc_val, 4),
    }
