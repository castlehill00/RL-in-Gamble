"""Shared neural network architectures with strict legal-action masking."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def _ortho_init(layer: nn.Linear, gain: float = np.sqrt(2.0)) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


class DuelingQNet(nn.Module):
    """Dueling Q-Network with legal-action-only mean advantage subtraction."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.LayerNorm(obs_dim),
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.v_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.a_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, action_dim),
        )

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(obs)
        v = self.v_head(feat)
        a = self.a_head(feat)
        mask_f = mask.float()
        legal_cnt = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_a = (a * mask_f).sum(dim=-1, keepdim=True) / legal_cnt
        q = v + (a - mean_a)
        return q.masked_fill(~mask, -1e9)


class MaskedActorCriticNet(nn.Module):
    """Actor-Critic network with exact illegal-action logit masking."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(obs_dim)
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.pi_head = nn.Linear(hidden, action_dim)
        self.v_head = nn.Linear(hidden, 1)

        _ortho_init(self.fc1, gain=np.sqrt(2.0))
        _ortho_init(self.fc2, gain=np.sqrt(2.0))
        _ortho_init(self.pi_head, gain=0.01)
        _ortho_init(self.v_head, gain=1.0)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        x = F.relu(self.fc1(self.norm(obs)))
        x = F.relu(self.fc2(x))
        logits = self.pi_head(x).masked_fill(~mask, -1e9)
        value = self.v_head(x).squeeze(-1)
        return logits, value

    def get_dist_and_value(self, obs: torch.Tensor, mask: torch.Tensor):
        logits, value = self.forward(obs, mask)
        dist = Categorical(logits=logits)
        return dist, value


class MaskedPolicyNet(nn.Module):
    """Supervised average-policy network for NFSP and Deep CFR."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(obs_dim),
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.net(obs)
        return logits.masked_fill(~mask, -1e9)

    def probs(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.forward(obs, mask)
        return F.softmax(logits, dim=-1)


class AdvantageNet(nn.Module):
    """Counterfactual Regret / Advantage network for Deep CFR."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(obs_dim),
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def regret_matching_np(advantages: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Convert raw advantage vector + boolean legal mask into Regret Matching+ strategy."""
    pos = np.maximum(advantages, 0.0) * mask.astype(np.float64)
    total = float(pos.sum())
    if total > 1e-12:
        return (pos / total).astype(np.float32)
    # Fallback: put 1.0 on the legal action with highest advantage (ties uniform)
    legal = np.flatnonzero(mask)
    best_val = np.max(advantages[legal])
    best_acts = legal[advantages[legal] >= best_val - 1e-9]
    probs = np.zeros(len(mask), dtype=np.float32)
    probs[best_acts] = 1.0 / len(best_acts)
    return probs
