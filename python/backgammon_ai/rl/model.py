from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Output class order: [win_1, win_2 (gammon), win_3 (bg), lose_1, lose_2, lose_3]
EQUITY_WEIGHTS = (1.0, 2.0, 3.0, -1.0, -2.0, -3.0)
FLIP_IDX = [3, 4, 5, 0, 1, 2]


def expected_equity(probs: torch.Tensor) -> torch.Tensor:
    """Convert 6 outcome probabilities into expected point equity in [-3, +3]."""
    weights = probs.new_tensor(EQUITY_WEIGHTS)
    return (probs * weights).sum(dim=-1)


def flip_probs(probs: torch.Tensor) -> torch.Tensor:
    """Flip outcome probabilities from opponent's perspective to current player's."""
    return probs[..., FLIP_IDX]


def outcome_to_target(points: int, won: bool = True) -> list[float]:
    """Build a 6-class one-hot target vector for a terminal game outcome."""
    vec = [0.0] * 6
    idx = (points - 1) if won else (3 + points - 1)
    vec[idx] = 1.0
    return vec


class TDGammonNet(nn.Module):
    def __init__(self, input_dim: int = 198, hidden_dim: int = 128) -> None:
        super().__init__()
        self.l1 = nn.Linear(input_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, 6)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        return self.l3(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(x), dim=-1)
