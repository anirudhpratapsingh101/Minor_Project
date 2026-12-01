"""MRI slice and volume loading: NIfTI volumes, plain images, or synthetic phantoms.
Supports both 2D slices and full 3D volumetric MRI scans.
"""

from pathlib import Path
import numpy as np


def load_slice(path: str | None = None, slice_index: int | None = None,
               add_lesion: bool = False) -> np.ndarray:
    """Return a 2D float32 slice normalized to [0, 1].

    - None: Shepp-Logan phantom (MRI-like test image, no data needed).
    - .nii / .nii.gz: middle axial slice unless slice_index is given.
    - image file (.png, .jpg): read as a grayscale image.
    """
    if path is None:
        from skimage.data import shepp_logan_phantom
        from skimage.transform import resize
        img = resize(shepp_logan_phantom(), (256, 256), anti_aliasing=True)
        img = _normalize(img)
        if add_lesion:
            img = _inject_synthetic_lesion_2d(img)
        return img

    p = Path(path)
    if p.suffixes[-2:] == [".nii", ".gz"] or p.suffix == ".nii":
        import nibabel as nib
        vol = np.asanyarray(nib.load(str(p)).dataobj).astype(np.float32)
        if vol.ndim == 4:  # drop time/channel dim
            vol = vol[..., 0]
        idx = slice_index if slice_index is not None else vol.shape[2] // 2
        slice_2d = _normalize(vol[:, :, idx])
        if add_lesion:
            slice_2d = _inject_synthetic_lesion_2d(slice_2d)
        return slice_2d

    from skimage.io import imread
    img = imread(str(p), as_gray=True)
    img = _normalize(img)
    if add_lesion:
        img = _inject_synthetic_lesion_2d(img)
    return img


def load_volume(path: str | None = None, target_shape: tuple[int, int, int] = (64, 128, 128),
                add_lesion: bool = False) -> np.ndarray:
    """Return a 3D float32 volume normalized to [0, 1] with shape (D, H, W).
    
    - None: generates a synthetic 3D multi-compartment brain volume with ventricles,
            cortex, white matter, and optional simulated lesion.
    - .nii / .nii.gz: loaded and resampled/resized if needed.
    """
    if path is None:
        return generate_synthetic_brain_3d(shape=target_shape, add_lesion=add_lesion)

    p = Path(path)
    if p.suffixes[-2:] == [".nii", ".gz"] or p.suffix == ".nii":
        import nibabel as nib
        from scipy.ndimage import zoom
        vol = np.asanyarray(nib.load(str(p)).dataobj).astype(np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]
        vol = _normalize(vol)
        # Resample to target shape if requested
        if target_shape is not None and vol.shape != target_shape:
            factors = [t / s for t, s in zip(target_shape, vol.shape)]
            vol = zoom(vol, factors, order=1)
            vol = _normalize(vol)
        if add_lesion:
            vol = _inject_synthetic_lesion_3d(vol)
        return vol

    raise ValueError(f"Unsupported 3D volume format for {path}. Expected .nii or .nii.gz")


def generate_synthetic_brain_3d(shape: tuple[int, int, int] = (64, 128, 128),
                                add_lesion: bool = True) -> np.ndarray:
    """Generate a realistic 3D synthetic Brain MRI volume with anatomically distinct
    tissues: scalp/skull, CSF, gray matter, white matter, ventricles, and an optional lesion.
    """
    d, h, w = shape
    z, y, x = np.ogrid[:d, :h, :w]
    cz, cy, cx = d / 2, h / 2, w / 2

    # Normalized ellipsoidal coordinates from center
    # Brain skull/head boundary
    head_rad_sq = ((z - cz) / (d * 0.45))**2 + ((y - cy) / (h * 0.42))**2 + ((x - cx) / (w * 0.38))**2
    # Cortex / Gray Matter
    cortex_rad_sq = ((z - cz) / (d * 0.40))**2 + ((y - cy) / (h * 0.38))**2 + ((x - cx) / (w * 0.34))**2
    # Deep White Matter
    wm_rad_sq = ((z - cz) / (d * 0.32))**2 + ((y - cy) / (h * 0.30))**2 + ((x - cx) / (w * 0.26))**2

    vol = np.zeros(shape, dtype=np.float32)
    vol[head_rad_sq <= 1.0] = 0.25  # Skull / scalp
    vol[cortex_rad_sq <= 1.0] = 0.55  # Gray matter
    vol[wm_rad_sq <= 1.0] = 0.75     # White matter

    # Ventricles (bilateral CSF structures near center)
    left_ventricle = ((z - cz) / (d * 0.22))**2 + ((y - cy) / (h * 0.18))**2 + ((x - (cx - w * 0.08)) / (w * 0.06))**2
    right_ventricle = ((z - cz) / (d * 0.22))**2 + ((y - cy) / (h * 0.18))**2 + ((x - (cx + w * 0.08)) / (w * 0.06))**2
    vol[left_ventricle <= 1.0] = 0.15
    vol[right_ventricle <= 1.0] = 0.15

    # Slight inter-hemispheric fissure
    fissure = np.abs(x - cx) <= (w * 0.015)
    vol[fissure & (cortex_rad_sq <= 1.0)] = 0.20

    if add_lesion:
        vol = _inject_synthetic_lesion_3d(vol)

    return _normalize(vol)


def _inject_synthetic_lesion_2d(img: np.ndarray) -> np.ndarray:
    """Inject a simulated hyperintense focal lesion with edema."""
    h, w = img.shape
    y, x = np.ogrid[:h, :w]
    # Focal hyperintense core in mid-left hemisphere
    cy, cx = int(h * 0.42), int(w * 0.35)
    r_core = (h * 0.06)
    dist_sq = (y - cy)**2 + (x - cx)**2
    
    # Core
    core_mask = dist_sq <= (r_core**2)
    # Peritumoral edema
    edema_mask = (dist_sq <= ((r_core * 1.8)**2)) & (~core_mask)
    
    img = img.copy()
    img[core_mask] = np.clip(img[core_mask] * 1.5 + 0.4, 0.0, 1.0)
    img[edema_mask] = np.clip(img[edema_mask] * 1.2 + 0.2, 0.0, 1.0)
    return img


def _inject_synthetic_lesion_3d(vol: np.ndarray) -> np.ndarray:
    """Inject a 3D ellipsoidal focal hyperintense lesion into the volume."""
    d, h, w = vol.shape
    z, y, x = np.ogrid[:d, :h, :w]
    cz, cy, cx = int(d * 0.50), int(h * 0.45), int(w * 0.35)
    rz, ry, rx = d * 0.08, h * 0.08, w * 0.07

    dist_core = ((z - cz) / rz)**2 + ((y - cy) / ry)**2 + ((x - cx) / rx)**2
    dist_edema = ((z - cz) / (rz * 1.6))**2 + ((y - cy) / (ry * 1.6))**2 + ((x - cx) / (rx * 1.6))**2

    vol = vol.copy()
    core_mask = dist_core <= 1.0
    edema_mask = (dist_edema <= 1.0) & (~core_mask)

    vol[core_mask] = np.clip(vol[core_mask] * 1.6 + 0.4, 0.0, 1.0)
    vol[edema_mask] = np.clip(vol[edema_mask] * 1.2 + 0.2, 0.0, 1.0)
    return vol


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    return arr
