"""Module from the supplied research notebook v5 (cell 9)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class GumbelTemporalSelector(nn.Module):
    '''End-to-end differentiable 2-layer MLP selector over candidate temporal triplets.'''
    def __init__(self, cue_dim: int = 3, hidden_dim: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cue_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        with torch.no_grad():
            nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
            nn.init.zeros_(self.mlp[0].bias)
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)

    def forward(self, cand_cues: torch.Tensor, tau: float = 1.0, hard: bool = True):
        prior = (0.55 * cand_cues[..., 0] + 0.35 * cand_cues[..., 1] - 0.25 * cand_cues[..., 2])
        logits = self.mlp(cand_cues).squeeze(-1) + prior
        if self.training:
            weights = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        else:
            idx = logits.argmax(dim=-1)
            weights = F.one_hot(idx, num_classes=logits.shape[-1]).to(logits.dtype)
        return weights, logits
