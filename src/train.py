"""Fit an Implicit Neural Representation (SIREN or Fourier-SIREN) to an MRI scan.

The trained network weights are the compressed representation of the scan.
Supports coordinate batching for large 3D volumes, learning rate scheduling,
Fourier feature positional encoding, and physical disk quantization export (FP32, FP16, and INT8).
"""

import gzip
import io
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from .inr import Siren, FourierSiren, make_coord_grid


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    try:
        import torch_xla.core.xla_model as xm
        return xm.xla_device()
    except ImportError:
        pass
    return torch.device("cpu")


def fit_inr(data: np.ndarray,
            inr_type: str = "fourier",
            hidden: int = 128,
            layers: int = 3,
            num_frequencies: int = 6,
            epochs: int = 1200,
            lr: float = 1e-4,
            batch_size: int | None = None,
            log_every: int = 200) -> tuple[nn.Module, np.ndarray]:
    """Train an INR on `data` (2D (H, W) or 3D (D, H, W) in [0, 1]).
    
    inr_type: 'fourier' (FourierSiren, recommended) or 'siren' (Standard SIREN).
    """
    device = pick_device()
    spatial_shape = data.shape
    ndim = len(spatial_shape)

    coords = make_coord_grid(spatial_shape, device=device)
    target = torch.from_numpy(data.astype(np.float32)).reshape(-1, 1).to(device)
    n_points = coords.shape[0]

    if inr_type == "fourier":
        model = FourierSiren(in_features=ndim, num_frequencies=num_frequencies,
                             hidden_features=hidden, hidden_layers=layers).to(device)
    else:
        model = Siren(in_features=ndim, hidden_features=hidden,
                      hidden_layers=layers).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    use_batching = batch_size is not None and batch_size < n_points

    for epoch in range(1, epochs + 1):
        model.train()
        if use_batching:
            indices = torch.randint(0, n_points, (batch_size,), device=device)
            batch_coords = coords[indices]
            batch_target = target[indices]
            pred = model(batch_coords)
            loss = torch.mean((pred - batch_target) ** 2)
        else:
            pred = model(coords)
            loss = torch.mean((pred - target) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()

        if epoch % log_every == 0 or epoch == 1:
            print(f"  epoch {epoch:>5}/{epochs}  mse={loss.item():.6f}")

    # Reconstruct the full grid in evaluation mode
    model.eval()
    with torch.no_grad():
        if n_points > 1_000_000:
            # Chunked reconstruction to prevent VRAM spikes
            recon_chunks = []
            chunk_size = 262_144
            for i in range(0, n_points, chunk_size):
                recon_chunks.append(model(coords[i:i + chunk_size]))
            recon_tensor = torch.cat(recon_chunks, dim=0)
        else:
            recon_tensor = model(coords)

        recon = recon_tensor.reshape(*spatial_shape).clamp(0, 1).cpu().numpy()

    return model, recon


def export_compressed_weights(model: nn.Module, outdir: Path | str) -> dict:
    """Physically serialize and compress model weights in FP32, FP16, and INT8.
    Measures actual on-disk bytes for true empirical compression evaluation.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()

    # 1. FP32 standard weights
    fp32_path = outdir / "model_fp32.pt"
    torch.save(state, fp32_path)
    fp32_bytes = fp32_path.stat().st_size

    # 2. FP16 half precision weights + gzip
    fp16_state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    fp16_gz_path = outdir / "model_fp16.pt.gz"
    buf = io.BytesIO()
    torch.save(fp16_state, buf)
    with gzip.open(fp16_gz_path, "wb", compresslevel=9) as f:
        f.write(buf.getvalue())
    fp16_gz_bytes = fp16_gz_path.stat().st_size

    # 3. Dynamic INT8 quantization
    quantized_state = {}
    for k, v in state.items():
        if v.is_floating_point():
            scale = (v.max() - v.min()) / 255.0
            zero_point = torch.round(-v.min() / (scale + 1e-8)).to(torch.int8)
            q_val = torch.clamp(torch.round(v / (scale + 1e-8)) + zero_point, 0, 255).to(torch.uint8)
            quantized_state[f"{k}.scale"] = scale
            quantized_state[f"{k}.zero_point"] = zero_point
            quantized_state[f"{k}.weight"] = q_val
        else:
            quantized_state[k] = v

    int8_gz_path = outdir / "model_int8.pt.gz"
    buf_int8 = io.BytesIO()
    torch.save(quantized_state, buf_int8)
    with gzip.open(int8_gz_path, "wb", compresslevel=9) as f:
        f.write(buf_int8.getvalue())
    int8_gz_bytes = int8_gz_path.stat().st_size

    return {
        "fp32_disk_bytes": fp32_bytes,
        "fp16_gz_disk_bytes": fp16_gz_bytes,
        "int8_gz_disk_bytes": int8_gz_bytes,
        "fp16_file": str(fp16_gz_path.name),
        "int8_file": str(int8_gz_path.name),
    }


def compression_stats(model: nn.Module, data: np.ndarray,
                      disk_stats: dict | None = None) -> dict:
    """Calculate theoretical and physical compression statistics."""
    n_params = sum(p.numel() for p in model.parameters())
    original_bytes = data.size * 4  # FP32 raw scan bytes (4 bytes per voxel/pixel)

    stats = {
        "num_parameters": n_params,
        "original_bytes": int(original_bytes),
        "compressed_bytes_fp32": int(n_params * 4),
        "compressed_bytes_fp16": int(n_params * 2),
        "compressed_bytes_int8": int(n_params * 1),
        "compression_ratio_fp32": float(original_bytes / (n_params * 4)),
        "compression_ratio_fp16": float(original_bytes / (n_params * 2)),
        "compression_ratio_int8": float(original_bytes / (n_params * 1)),
    }

    if disk_stats:
        stats["disk_fp16_gz_bytes"] = disk_stats["fp16_gz_disk_bytes"]
        stats["disk_int8_gz_bytes"] = disk_stats["int8_gz_disk_bytes"]
        stats["real_compression_ratio_fp16"] = float(original_bytes / disk_stats["fp16_gz_disk_bytes"])
        stats["real_compression_ratio_int8"] = float(original_bytes / disk_stats["int8_gz_disk_bytes"])

    return stats
