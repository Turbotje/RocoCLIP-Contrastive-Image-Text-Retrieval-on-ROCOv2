# src/rocov2clip/metrics.py
import torch


def recall_at_k(
    sim: torch.Tensor, ks: tuple[int, ...] = (1, 5, 10)
) -> dict[str, float]:  # sim matrice de similarité
    gt = sim.diagonal().unsqueeze(1)
    ranks = (sim > gt).sum(1)
    out = {f"R@{k}": (ranks < k).float().mean().item() * 100 for k in ks}
    out["medR"] = ranks.float().median().item() + 1
    return out
