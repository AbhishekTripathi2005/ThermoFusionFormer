"""Module from the supplied research notebook v5 (cell 9)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class GapFiLMModulator(nn.Module):
    '''Feature-wise Linear Modulation conditioning DAF frequency features on physical intervals.'''
    def __init__(self, channels: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, channels * 2)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, gap_dt: torch.Tensor) -> torch.Tensor:
        if gap_dt is None:
            return feat
        if gap_dt.shape[0] != feat.shape[0]:
            gap_dt = gap_dt[:1].expand(feat.shape[0], -1)
        g_in = gap_dt.to(device=feat.device, dtype=feat.dtype)
        gamma_beta = self.net(g_in)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return feat * (1.0 + gamma) + beta

# ==========================================================================
# NOVELTY MODULE 2: Differentiable Gumbel-Softmax Temporal Selector
# ==========================================================================
