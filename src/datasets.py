"""Clinical Neuroimaging Cohort Indexer & Dataset Loader.

Catalogs and loads real patient MRI scans across:
- Glioma / Glioblastoma Multiforme (Intra-axial malignant neoplasm)
- Meningioma (Extra-axial benign neoplasm)
- Pituitary Adenoma (Sellar / Parasellar neuroendocrine mass)
- Normal Intracranial Control (Symmetrical healthy brain parenchyma)
- 3D Volumetric Patient Series (TCGA-LGG Multi-Slice Series & Human 3D NIfTI)
"""

from pathlib import Path
from PIL import Image
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
COHORT_DIR = (
    _PROJECT_ROOT / "data" / "clinical_cohort"
    if (_PROJECT_ROOT / "data" / "clinical_cohort").exists()
    else _PROJECT_ROOT / "clinical_cohort"
)
SAMPLE_DIR = _PROJECT_ROOT / "data" / "sample_scans"

CATEGORY_METADATA = {
    "glioma": {
        "label": "Glioma / Glioblastoma",
        "description": "Malignant intra-axial neuroepithelial tumor with parenchymal infiltration and mass effect",
        "modality": "Axial T1-CE / FLAIR",
        "risk_level": "High (Malignancy)"
    },
    "meningioma": {
        "label": "Meningioma",
        "description": "Extra-axial dural-based circumscribed mass with homogeneous contrast enhancement",
        "modality": "Axial T1-CE",
        "risk_level": "Moderate (Benign / Compressive)"
    },
    "pituitary": {
        "label": "Pituitary Adenoma",
        "description": "Sellar / parasellar mass with expansion of the sella turcica and optic chiasm proximity",
        "modality": "Coronal / Axial T1-CE",
        "risk_level": "Moderate (Endocrine / Compressive)"
    },
    "healthy_control": {
        "label": "Normal Control",
        "description": "Unremarkable study. Symmetrical brain parenchyma without focal mass lesion or signal anomaly",
        "modality": "Axial T2 / FLAIR",
        "risk_level": "None (Healthy Control)"
    },
    "volumes_3d": {
        "label": "3D Volumetric Patient Series",
        "description": "Full continuous volumetric slice series / 3D stereotaxic NIfTI volume",
        "modality": "3D Volumetric Sequence",
        "risk_level": "Variable (3D Clinical Data)"
    }
}


def get_clinical_cohort(category_filter: str | None = None) -> list[dict]:
    """Scan and return list of all available clinical patient scans."""
    scans = []

    if COHORT_DIR.exists():
        for cat_dir in sorted(COHORT_DIR.iterdir()):
            if not cat_dir.is_dir():
                continue
            cat_name = cat_dir.name
            if category_filter and category_filter != "all" and cat_name != category_filter:
                continue

            meta = CATEGORY_METADATA.get(cat_name, {
                "label": cat_name.capitalize(),
                "description": "Clinical MRI Scan",
                "modality": "Brain MRI",
                "risk_level": "Diagnostic"
            })

            file_list = sorted([
                f for f in cat_dir.iterdir()
                if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".gif", ".nii", ".gz"]
            ])

            for idx, f in enumerate(file_list, 1):
                patient_id = f"PT-{cat_name[:4].upper()}-{idx:02d}"
                is_3d = f.suffix.lower() in [".gif", ".nii", ".gz"]
                scans.append({
                    "id": f"{cat_name}_{f.stem}",
                    "patient_id": patient_id,
                    "filename": f.name,
                    "category": cat_name,
                    "category_label": meta["label"],
                    "description": meta["description"],
                    "modality": meta["modality"],
                    "risk_level": meta["risk_level"],
                    "is_3d": is_3d,
                    "type": "3D Volumetric Scan" if is_3d else "2D Diagnostic Slice",
                    "path": f
                })

    if SAMPLE_DIR.exists() and (not category_filter or category_filter == "all"):
        for f in sorted(SAMPLE_DIR.iterdir()):
            if f.suffix.lower() in [".gif", ".nii", ".gz", ".png"] and not any(s["filename"] == f.name for s in scans):
                is_3d = f.suffix.lower() in [".gif", ".nii", ".gz"]
                scans.append({
                    "id": f"sample_{f.stem}",
                    "patient_id": f"REF-{f.stem[:6].upper()}",
                    "filename": f.name,
                    "category": "volumes_3d" if is_3d else "glioma",
                    "category_label": "3D Reference" if is_3d else "TCGA Reference",
                    "description": "Verified reference neuroimaging scan",
                    "modality": "Multi-planar Clinical MRI",
                    "risk_level": "Diagnostic Reference",
                    "is_3d": is_3d,
                    "type": "3D Volumetric Scan" if is_3d else "2D Diagnostic Slice",
                    "path": f
                })

    return scans


def load_cohort_scan(scan_info: dict) -> tuple[np.ndarray, dict]:
    """Load scan array and return normalized float32 array in [0, 1]."""
    filepath = Path(scan_info["path"])

    if filepath.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif"]:
        img = Image.open(filepath).convert("L")
        arr = np.array(img, dtype=np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        return arr, scan_info

    elif filepath.suffix.lower() == ".gif":
        img = Image.open(filepath)
        frames = []
        try:
            while True:
                frames.append(np.array(img.convert("L"), dtype=np.float32))
                img.seek(img.tell() + 1)
        except EOFError:
            pass
        vol = np.stack(frames, axis=0)
        vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
        return vol, scan_info

    elif filepath.suffix.lower() in [".nii", ".gz"]:
        import nibabel as nib
        vol = np.asanyarray(nib.load(str(filepath)).dataobj).astype(np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]
        if vol.shape[0] > vol.shape[2]:
            vol = np.moveaxis(vol, -1, 0)
        vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
        return vol, scan_info

    raise ValueError(f"Unsupported format: {filepath}")
