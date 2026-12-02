from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_EPS = 1e-8


def safe_normalize(x: torch.Tensor, dim: int = -1, eps: float = _EPS) -> torch.Tensor:
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))


def polar_decompose(v: torch.Tensor, eps: float = _EPS) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return geodesic/tangent radius r and angular direction u."""
    r = v.norm(p=2, dim=1)
    u = v / r.clamp_min(eps).unsqueeze(1)
    return r, u


def sc_factor(r: torch.Tensor, curvature: float = 0.0, eps: float = 1e-6) -> torch.Tensor:
    """S_c(r) in the constant-curvature polar metric.

    ds^2 = dr^2 + S_c(r)^2 dOmega^2
    """
    if abs(curvature) < 1e-12:
        return r.clamp_min(eps)
    if curvature > 0:
        c = torch.as_tensor(curvature, dtype=r.dtype, device=r.device)
        sqrt_c = torch.sqrt(c)
        # stay away from the singularity of the spherical normal ball
        rr = torch.clamp(r, min=eps, max=(torch.pi / sqrt_c).item() - eps)
        return torch.sin(sqrt_c * rr) / sqrt_c
    c = torch.as_tensor(-curvature, dtype=r.dtype, device=r.device)
    sqrt_c = torch.sqrt(c)
    rr = r.clamp_min(eps)
    return torch.sinh(sqrt_c * rr) / sqrt_c


class ProjectionHead(nn.Module):
    """Project latent vectors into origin tangent coordinates."""

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.skip = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.skip.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # residual projection is more stable than a completely free head
        return self.skip(x) + self.net(x)



class RiemannianPolarProjector(nn.Module):
    """Create tangent polar coordinates for multiple RAPID representations."""

    def __init__(self, dim: int, modality_names: Sequence[str], dropout: float = 0.0):
        super().__init__()
        self.modality_names = list(modality_names)
        self.heads = nn.ModuleDict({name: ProjectionHead(dim, dropout=dropout) for name in self.modality_names})

    def forward(self, embeddings: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for name in self.modality_names:
            v = self.heads[name](embeddings[name])
            r, u = polar_decompose(v)
            out[f"v_{name}"] = v
            out[f"r_{name}"] = r
            out[f"u_{name}"] = u
        return out


@dataclass
class APALossConfig:
    lambda_ang: float = 0.1
    gamma: float = 10.0
    conf_thresh: float = 0.6
    radial_tau: float = 1.0
    curvature: float = 0.0


class OnlinePrototypeState:
    """Container for pseudo labels/prototypes refreshed by the trainer."""

    def __init__(self):
        self.labels: Optional[torch.Tensor] = None
        self.confidence: Optional[torch.Tensor] = None
        self.prototypes: Optional[torch.Tensor] = None
        self.n_clusters: int = 0

    @property
    def ready(self) -> bool:
        return self.labels is not None and self.confidence is not None and self.prototypes is not None


def _weighted_mean_prototypes(
    reps: torch.Tensor,
    labels: torch.Tensor,
    confidence: torch.Tensor,
    n_clusters: int,
    eps: float = _EPS,
) -> torch.Tensor:
    dim = reps.shape[1]
    proto = reps.new_zeros(n_clusters, dim)
    weight_sum = reps.new_zeros(n_clusters, 1)
    for k in range(n_clusters):
        mask = labels == k
        if mask.any():
            w = confidence[mask].unsqueeze(1).clamp_min(0.0)
            proto[k] = (reps[mask] * w).sum(dim=0) / w.sum().clamp_min(eps)
            weight_sum[k] = w.sum()
    # for empty clusters, use the global mean to avoid NaNs
    empty = weight_sum.squeeze(1) <= eps
    if empty.any():
        proto[empty] = reps.mean(dim=0, keepdim=True)
    return safe_normalize(proto, dim=1)




def angular_prototype_loss(
    u_list: Sequence[torch.Tensor],
    r_list: Sequence[torch.Tensor],
    labels: torch.Tensor,
    confidence: torch.Tensor,
    prototypes: torch.Tensor,
    gamma: float = 10.0,
    conf_thresh: float = 0.6,
    radial_tau: float = 1.0,
    eps: float = _EPS,
) -> torch.Tensor:
    """Prototype-guided angular semantic alignment.

    Pseudo labels and confidence are refreshed outside this function.  Prototypes
    are normalized directions in the combined representation space.
    """
    proto = safe_normalize(prototypes.detach(), dim=1)
    mask = (confidence >= conf_thresh) & (labels >= 0) & (labels < proto.shape[0])
    if int(mask.sum().item()) < 2:
        return u_list[0].new_tensor(0.0)

    losses = []
    for u, r in zip(u_list, r_list):
        u_m = safe_normalize(u[mask], dim=1)
        logits = gamma * torch.matmul(u_m, proto.t())
        y = labels[mask].long()

        # normalize radii inside the confident subset before applying reliability weight
        r_m = r[mask]
        r_norm = (r_m - r_m.mean()) / r_m.std(unbiased=False).clamp_min(eps)
        weights = confidence[mask].float() * torch.exp(-radial_tau * torch.relu(r_norm))
        ce = F.cross_entropy(logits, y, reduction="none")
        losses.append((weights * ce).sum() / weights.sum().clamp_min(eps))

    return torch.stack(losses).mean()





def sinkhorn_plan(cost: torch.Tensor, epsilon: float = 0.05, iters: int = 30) -> torch.Tensor:
    """Small dense Sinkhorn solver for minibatch coupling."""
    n, m = cost.shape
    # Stabilize by removing the minimum before exponentiating.
    k = torch.exp(-(cost - cost.min()).clamp_min(0.0) / max(epsilon, 1e-6)).clamp_min(1e-12)
    a = cost.new_full((n,), 1.0 / max(n, 1))
    b = cost.new_full((m,), 1.0 / max(m, 1))
    u = torch.ones_like(a)
    v = torch.ones_like(b)
    for _ in range(iters):
        u = a / (k @ v).clamp_min(1e-12)
        v = b / (k.t() @ u).clamp_min(1e-12)
    pi = u.unsqueeze(1) * k * v.unsqueeze(0)
    return pi / pi.sum().clamp_min(1e-12)



class APALoss(nn.Module):

    def __init__(self, modality_names: Sequence[str], config: APALossConfig):
        super().__init__()
        self.modality_names = list(modality_names)
        self.config = config

    def forward(
        self,
        results: Dict[str, torch.Tensor],
        proto_state: OnlinePrototypeState,
        epoch: int,
        spatial: Optional[torch.Tensor] = None,
        adj_feature_by_modality: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        cfg = self.config
        device = results[f"r_{self.modality_names[0]}"].device
        zero = torch.zeros((), dtype=results[f"r_{self.modality_names[0]}"].dtype, device=device)

        r_list = [results[f"r_{name}"] for name in self.modality_names]
        u_list = [results[f"u_{name}"] for name in self.modality_names]
        v_list = [results[f"v_{name}"] for name in self.modality_names]

        if proto_state.ready:
            labels = proto_state.labels.to(device)
            conf = proto_state.confidence.to(device)
            protos = proto_state.prototypes.to(device)
            # class-aware radial loss is safer after pseudo labels are ready;
            # blend with global loss for stability.

            l_ang = angular_prototype_loss(
                u_list,
                r_list,
                labels,
                conf,
                protos,
                gamma=cfg.gamma,
                conf_thresh=cfg.conf_thresh,
                radial_tau=cfg.radial_tau,
            )
        else:
            labels = None
            conf = None
            l_ang = zero


        total = cfg.lambda_ang * l_ang
        logs = {
            "rfm_total": float(total.detach().cpu()),
            "rfm_ang": float(l_ang.detach().cpu()),
        }
        return total, logs


def build_prototypes_from_labels(
    combined_v: torch.Tensor,
    labels: torch.Tensor,
    confidence: torch.Tensor,
    n_clusters: int,
) -> torch.Tensor:
    """Public helper used by the trainer after sklearn pseudo-label refresh."""
    return _weighted_mean_prototypes(combined_v, labels, confidence, n_clusters)
