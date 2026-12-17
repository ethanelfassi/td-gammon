from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Sequence

from backgammon_ai._core import Board, Game, TurnMove


class Agent(ABC):
    name: str = "Agent"

    @abstractmethod
    def select_turn(self, game: Game, legal_turns: Sequence[TurnMove]) -> int:
        """Return the index into `legal_turns` to play."""


class RandomAgent(Agent):
    name = "Random"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def select_turn(self, game: Game, legal_turns: Sequence[TurnMove]) -> int:
        if len(legal_turns) <= 1:
            return 0
        return self._rng.randrange(len(legal_turns))


class HeuristicAgent(Agent):
    """Classical Backgammon heuristic evaluating afterstates.

    Evaluates:
    - Pip count advantage
    - Made points (2+ checkers) and consecutive primes (especially in home board)
    - Exposed blots (weighted higher when opponent can reach or hit)
    - Checkers on the bar (heavy penalty for own bar, bonus for opponent bar)
    - Borne-off checkers
    - Anchor points in opponent's home board
    """

    name = "Heuristic"

    def select_turn(self, game: Game, legal_turns: Sequence[TurnMove]) -> int:
        if len(legal_turns) <= 1:
            return 0

        player = game.board().turn
        best_idx = 0
        best_score = float("-inf")

        for idx, turn in enumerate(legal_turns):
            score = self._evaluate_afterstate(turn.afterstate, player)
            if score > best_score:
                best_score = score
                best_idx = idx

        return best_idx

    @staticmethod
    def _evaluate_afterstate(board: Board, player: str) -> float:
        # Canonicalize from `player`'s perspective (even though afterstate.turn is opponent).
        points = board.points
        if player == "white":
            my_pts = [points[i] for i in range(24)]
            my_bar, opp_bar = board.bar[0], board.bar[1]
            my_off, opp_off = board.borne_off[0], board.borne_off[1]
            my_pips = board.pip_count("white")
            opp_pips = board.pip_count("black")
        else:
            # Flip so index 0..5 is player's home board and positive = player
            my_pts = [-points[23 - i] for i in range(24)]
            my_bar, opp_bar = board.bar[1], board.bar[0]
            my_off, opp_off = board.borne_off[1], board.borne_off[0]
            my_pips = board.pip_count("black")
            opp_pips = board.pip_count("white")

        if my_off == 15:
            return 10_000.0

        score = 0.0

        # 1. Pip advantage
        score += (opp_pips - my_pips) * 0.45

        # 2. Bar & bear-off
        score -= my_bar * 18.0
        score += opp_bar * 16.0
        score += my_off * 10.0

        # Check if opponent has checkers behind our blot (contact vs pure race)
        furthest_opp = -1
        for i in range(24):
            if my_pts[i] < 0:
                furthest_opp = i
                break
        if opp_bar > 0:
            furthest_opp = -1  # Opponent enters from index 23, behind everything

        # 3. Points, blots, primes, anchors
        consecutive_made = 0
        max_prime = 0

        for i in range(24):
            val = my_pts[i]
            if val >= 2:
                consecutive_made += 1
                if consecutive_made > max_prime:
                    max_prime = consecutive_made
                # Home board points (0..5) are very valuable
                if i <= 5:
                    score += 4.5
                elif i <= 11:
                    score += 2.5
                elif i >= 18:
                    # Anchor in opponent's home board
                    score += 3.2
                else:
                    score += 1.5
                # Slight penalty for over-stacking > 4 checkers on non-bearoff points
                if val > 4 and i > 5:
                    score -= (val - 4) * 0.6
            else:
                consecutive_made = 0

            if val == 1:
                # Blot: dangerous if opponent can hit (opp has checkers at index < i or on bar)
                in_danger = opp_bar > 0 or (furthest_opp != -1 and furthest_opp < i)
                if in_danger:
                    # Closer to home board = higher pip loss if hit
                    danger_weight = 4.0 + (23 - i) * 0.25
                    score -= danger_weight
                else:
                    score -= 0.5

        if max_prime >= 3:
            score += (max_prime - 2) * 3.5

        return score
