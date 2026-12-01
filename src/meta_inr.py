"""Meta-Learned Implicit Neural Representation & Dataset Prior Compression.

References:
- Tancik et al., "Learned Initializations for Implicit Neural Representations" (NeurIPS 2020)
- Dupont et al., "COIN: COmpression with Implicit Neural representations" (ICLR 2021)
- Mehta et al., "Modulated Periodic Activations for Generalizable Implicit Neural Representations" (CVPR 2021)

"""

import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from .inr import Siren, FourierSiren, SineLayer, make_coord_grid


class ModulatedSineLayer(nn.Module):
    """Sine layer with latent modulation (shift and scale) from patient code."""
    def __init__(self, in_features: int, out_features: int, latent_dim: int = 128,
                 is_first: bool = False, omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        self.mod_scale = nn.Linear(latent_dim, out_features)
        self.mod_shift = nn.Linear(latent_dim, out_features)
        
        with torch.no_grad():
            if is_first:
                bound = 1.0 / in_features
            else:
                bound = math.sqrt(6.0 / in_features) / omega_0
            self.linear.weight.uniform_(-bound, bound)
            nn.init.zeros_(self.mod_shift.weight)
            nn.init.zeros_(self.mod_shift.bias)
            nn.init.zeros_(self.mod_scale.weight)
            nn.init.ones_(self.mod_scale.bias)

    def forward(self, x: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        gamma = self.mod_scale(latent).unsqueeze(0)  
        beta = self.mod_shift(latent).unsqueeze(0)   
        h = h * gamma + beta
        return torch.sin(self.omega_0 * h)


class LatentModulatedSIREN(nn.Module):
    """Generalizable Cohort INR: A shared network modulated by per-patient latent codes.
    Allows compressing hundreds of patient scans into tiny 256-dim latent vectors!
    """
    def __init__(self, in_features: int = 2, latent_dim: int = 128,
                 hidden_features: int = 128, hidden_layers: int = 3,
                 out_features: int = 1, omega_0: float = 30.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.layers = nn.ModuleList([
            ModulatedSineLayer(in_features, hidden_features, latent_dim=latent_dim, is_first=True, omega_0=omega_0)
        ])
        for _ in range(hidden_layers):
            self.layers.append(
                ModulatedSineLayer(hidden_features, hidden_features, latent_dim=latent_dim, omega_0=omega_0)
            )
        self.final_linear = nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_features) / omega_0
            self.final_linear.weight.uniform_(-bound, bound)

    def forward(self, coords: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        h = coords
        for layer in self.layers:
            h = layer(h, latent)
        return self.final_linear(h)


def pretrain_cohort_prior(cohort_scans: list[dict],
                          num_epochs: int = 50,
                          batch_scans: int = 8,
                          lr: float = 3e-4,
                          device=None) -> nn.Module:
    """Pre-trains a shared base coordinate prior across a large cohort of clinical scans.
    Learns common intracranial structure (skull, CSF, ventricles, gray/white matter).
    """
    from .datasets import load_cohort_scan
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FourierSiren(in_features=2, num_frequencies=6, hidden_features=128, hidden_layers=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"Pre-training Learned INR Prior across {len(cohort_scans)} patient scans...")
  
    loaded_data = []
    for s in cohort_scans[:batch_scans * 4]:
        try:
            arr, _ = load_cohort_scan(s)
            if arr.ndim == 3:
                arr = arr[arr.shape[0] // 2]
            loaded_data.append(arr)
        except Exception:
            continue

    if not loaded_data:
        return model

    for ep in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for scan_arr in loaded_data[:batch_scans]:
            coords = make_coord_grid(scan_arr.shape, device=device)
            target = torch.from_numpy(scan_arr.astype(np.float32)).reshape(-1, 1).to(device)
            indices = torch.randint(0, coords.shape[0], (32768,), device=device)
            
            pred = model(coords[indices])
            loss = torch.mean((pred - target[indices]) ** 2)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()

        if ep % 10 == 0 or ep == 1:
            print(f"  Prior Epoch {ep:>3}/{num_epochs} | Cohort Mean MSE: {total_loss / len(loaded_data[:batch_scans]):.6f}")

    return model
