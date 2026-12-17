from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from backgammon_ai._core import Game, TurnMove, encode_afterstates
from backgammon_ai.agents import Agent
from backgammon_ai.rl.model import TDGammonNet, expected_equity

ALL_DICE: list[tuple[int, int, float]] = [
    (d1, d2, (1.0 / 36.0) if d1 == d2 else (2.0 / 36.0))
    for d1 in range(1, 7)
    for d2 in range(d1, 7)
]


class TDGammonAgent(Agent):
    name = "TDGammon"

    def __init__(self, model: TDGammonNet) -> None:
        self.model = model
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(
        cls, path: str, device: str = "cpu", **kwargs
    ) -> "TDGammonAgent":
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model = TDGammonNet(
                input_dim=checkpoint.get("input_dim", 198),
                hidden_dim=checkpoint.get("hidden_dim", 128),
            )
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model = TDGammonNet()
            model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()
        return cls(model, **kwargs)

    def select_turn(self, game: Game, legal_turns: Sequence[TurnMove]) -> int:
        if len(legal_turns) <= 1:
            return 0
        with torch.no_grad():
            turns_encoded = encode_afterstates(legal_turns)
            turns_encoded_torch = torch.from_numpy(turns_encoded)
            probs = self.model(turns_encoded_torch.to(self.device))
            equities = expected_equity(probs)
            return int(torch.argmin(equities).item())


class TDGammon2PlyAgent(TDGammonAgent):
    name = "TDGammon-2Ply"

    def __init__(self, model: TDGammonNet, top_k: int = 8) -> None:
        super().__init__(model)
        self.top_k = top_k

    def select_turn(self, game: Game, legal_turns: Sequence[TurnMove]) -> int:
        if len(legal_turns) <= 1:
            return 0
        with torch.no_grad():
            turns_encoded = encode_afterstates(legal_turns)
            probs = self.model(torch.from_numpy(turns_encoded).to(self.device))
            equities = expected_equity(probs)
            k = min(self.top_k, len(legal_turns))
            best_candidates = torch.topk(equities, k, largest=False).indices.tolist()

            chunks: list[np.ndarray] = []
            slices: list[tuple[int, float, int]] = []
            scores: dict[int, float] = {cand_idx: 0.0 for cand_idx in best_candidates}

            for cand_idx in best_candidates:
                after = legal_turns[cand_idx].afterstate
                if after.borne_off[0] == 15 or after.borne_off[1] == 15:
                    scores[cand_idx] = 10.0
                    continue
                for d1, d2, prob in ALL_DICE:
                    replies = after.legal_turns(d1, d2)
                    chunks.append(encode_afterstates(replies))
                    slices.append((cand_idx, prob, len(replies)))

            if chunks:
                all_after = torch.from_numpy(np.concatenate(chunks, axis=0)).to(self.device)
                all_probs = self.model(all_after)
                all_eq = expected_equity(all_probs)

                pos = 0
                for cand_idx, prob, n in slices:
                    worst_for_me = float(all_eq[pos : pos + n].min().item())
                    scores[cand_idx] += prob * worst_for_me
                    pos += n

            return int(max(scores, key=scores.__getitem__))
