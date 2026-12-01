"""NeuralMRI 2.0: High-Performance MRI Compression & Automated Radiology AI Pipeline.

Pipeline:
Clinical MRI (TCGA-LGG / 3D Volumetric NIfTI) -> Continuous Coordinate Fitting
-> Fourier-SIREN Encoding -> FP16/INT8 Dynamic Quantization -> High-Fidelity Reconstruction
-> Deep Learning Lesion Segmentation (U-Net) -> Structured Clinical Radiology Report.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.analysis import detect_findings
from src.data import load_slice, load_volume
from src.datasets import list_available_clinical_scans, load_clinical_scan
from src.evaluate import reconstruction_metrics
from src.report import generate_report
from src.train import compression_stats, export_compressed_weights, fit_inr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["tcga_lgg_glioma", "tcga_patient_vol_1", "tcga_patient_vol_2", "human_3d_nii", "synthetic_3d_tumor"],
                    default=None, help="Preset clinical dataset scan ID")
    ap.add_argument("--mode", choices=["2d", "3d"], default="3d",
                    help="Mode: 2d (single slice) or 3d (volumetric scan)")
    ap.add_argument("--input", help="Custom MRI file path (.nii/.nii.gz/.png/.jpg)")
    ap.add_argument("--inr-type", choices=["fourier", "siren"], default="fourier",
                    help="INR Architecture: 'fourier' (Fourier-SIREN) or 'siren'")
    ap.add_argument("--slice", type=int, default=None,
                    help="Slice index for NIfTI volumes (default: middle slice)")
    ap.add_argument("--add-lesion", action="store_true",
                    help="Inject simulated pathology into phantom")
    ap.add_argument("--hidden", type=int, default=128,
                    help="Hidden features per layer (default: 128)")
    ap.add_argument("--layers", type=int, default=3,
                    help="Hidden sinusoidal layers (default: 3)")
    ap.add_argument("--epochs", type=int, default=1200,
                    help="Training epochs for INR compression (default: 1200)")
    ap.add_argument("--lr", type=float, default=2e-4,
                    help="Optimizer learning rate (default: 2e-4)")
    ap.add_argument("--batch-size", type=int, default=65536,
                    help="Coordinate batch size for 3D scans (default: 65536)")
    ap.add_argument("--unet-model", default=None,
                    help="Path to trained U-Net checkpoint")
    ap.add_argument("--outdir", default="outputs",
                    help="Output directory for reports, metrics, weights, and plots")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\n========================================================")
    print(f"  NeuralMRI 2.0: Continuous Coordinate Compression & CAD")
    print(f"========================================================")

    # 1. Load Data
    if args.dataset is not None:
        data, meta = load_clinical_scan(args.dataset)
        source_name = meta["name"]
        ndim = data.ndim
        mode = f"{ndim}D"
    elif args.input:
        source_name = args.input
        mode = args.mode.upper()
        if args.mode == "2d":
            data = load_slice(args.input, slice_index=args.slice, add_lesion=args.add_lesion)
        else:
            data = load_volume(args.input, add_lesion=args.add_lesion)
    else:
        # Default to real clinical glioma scan if available, else 3D volume
        data, meta = load_clinical_scan("tcga_patient_vol_1")
        source_name = meta["name"]
        ndim = data.ndim
        mode = f"{ndim}D"

    print(f"Dataset / Source: {source_name}")
    print(f"Dimensions:       {data.shape} ({data.size:,} voxels)")
    print(f"INR Model:        {args.inr_type.upper()}-SIREN ({args.layers} layers x {args.hidden} width)")
    print(f"Target Epochs:    {args.epochs}")
    print(f"========================================================\n")

    # 2. Train Implicit Neural Representation
    print(f"[1/4] Training continuous coordinate compression network...")
    model, recon = fit_inr(data, inr_type=args.inr_type, hidden=args.hidden,
                           layers=args.layers, epochs=args.epochs, lr=args.lr,
                           batch_size=args.batch_size)

    # 3. Quantize Weights & Physical Serialization
    print(f"[2/4] Quantizing weights & exporting compressed artifacts (FP16/INT8)...")
    disk_stats = export_compressed_weights(model, outdir)
    stats = compression_stats(model, data, disk_stats)

    # 4. Metric Evaluation
    print(f"[3/4] Evaluating multi-metric reconstruction fidelity...")
    metrics = reconstruction_metrics(data, recon)
    print(f"      PSNR: {metrics['psnr_db']:.2f} dB | SSIM: {metrics['ssim']:.4f} | MSE: {metrics['mse']:.7f} | NCC: {metrics['ncc']:.4f}")
    print(f"      FP16 Compression: {stats['real_compression_ratio_fp16']:.2f}x | INT8 Compression: {stats['real_compression_ratio_int8']:.2f}x")

    # 5. Finding Detection & Structured Clinical Report
    print(f"[4/4] Executing deep learning lesion segmentation & synthesizing clinical report...")
    findings, mask = detect_findings(recon, model_path=args.unet_model)
    print(f"      Detected {len(findings)} clinical finding(s).")

    report = generate_report(findings, metrics, stats, source=source_name, dimensions=mode)
    (outdir / "report.txt").write_text(report, encoding="utf-8")

    # Metrics JSON
    clean_findings = [
        {k: (list(v) if isinstance(v, (tuple, np.ndarray)) else v) for k, v in f.items()}
        for f in findings
    ]
    (outdir / "metrics.json").write_text(json.dumps(
        {"metrics": metrics, "compression": stats, "findings": clean_findings},
        indent=2
    ), encoding="utf-8")

    # Save Arrays
    np.save(outdir / "reconstruction.npy", recon)
    if mask.sum() > 0:
        np.save(outdir / "segmentation_mask.npy", mask)

    # Visual Multi-Panel Output
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    if data.ndim == 2:
        disp_orig = data
        disp_recon = recon
        disp_mask = mask
    else:
        mid = data.shape[0] // 2
        disp_orig = data[mid]
        disp_recon = recon[mid]
        disp_mask = mask[mid]

    disp_err = np.abs(disp_orig - disp_recon)

    axes[0].imshow(disp_orig, cmap="gray")
    axes[0].set_title("Original Scan", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(disp_recon, cmap="gray")
    axes[1].set_title(f"Reconstruction ({args.inr_type.upper()}-SIREN)\nPSNR {metrics['psnr_db']:.1f} dB | SSIM {metrics['ssim']:.3f}",
                      fontsize=11, fontweight="bold")
    axes[1].axis("off")

    im2 = axes[2].imshow(disp_err, cmap="inferno")
    axes[2].set_title(f"Error Heatmap\nMSE {metrics['mse']:.6f}", fontsize=11, fontweight="bold")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    axes[3].imshow(disp_recon, cmap="gray")
    if disp_mask.sum() > 0:
        overlay = np.ma.masked_where(disp_mask == 0, disp_mask)
        axes[3].imshow(overlay, cmap="spring", alpha=0.6)
        axes[3].set_title(f"AI Segmentation Overlay\n({len(findings)} Finding(s))", fontsize=11, fontweight="bold", color="darkred")
    else:
        axes[3].set_title("AI Segmentation Overlay\n(No Pathology)", fontsize=11, fontweight="bold", color="green")
    axes[3].axis("off")

    fig.tight_layout()
    fig.savefig(outdir / "comparison.png", dpi=200)
    plt.close(fig)

    print(f"\n========================================================")
    print(f"Pipeline Complete! Output Artifacts in '{outdir}':")
    for f in sorted(outdir.iterdir()):
        print(f"  • {f.name} ({f.stat().st_size / 1024:.1f} KB)")
    print(f"========================================================\n")
    print(report)


if __name__ == "__main__":
    main()
