from __future__ import annotations

import time
from backgammon_ai._core import Game
from backgammon_ai.agents import Agent, HeuristicAgent, RandomAgent


def run_matchup(
    white_agent: Agent,
    black_agent: Agent,
    num_games: int,
    base_seed: int = 1000,
) -> dict[str, float]:
    total_turns = 0
    white_wins = 0
    black_wins = 0
    total_points_w = 0
    total_points_b = 0
    gammons = 0
    backgammons = 0

    t0 = time.perf_counter()
    for i in range(num_games):
        game = Game(seed=base_seed + i)
        while not game.is_over():
            game.roll_dice()
            turns = game.legal_turns()
            agent = white_agent if game.board().turn == "white" else black_agent
            idx = agent.select_turn(game, turns)
            game.apply_turn(idx)
            total_turns += 1

        outcome = game.outcome()
        assert outcome is not None
        if outcome.winner == "white":
            white_wins += 1
            total_points_w += outcome.points
        else:
            black_wins += 1
            total_points_b += outcome.points

        if outcome.points == 2:
            gammons += 1
        elif outcome.points == 3:
            backgammons += 1

    elapsed = time.perf_counter() - t0
    return {
        "games": num_games,
        "elapsed_s": elapsed,
        "games_per_s": num_games / elapsed,
        "turns_per_s": total_turns / elapsed,
        "avg_turns": total_turns / num_games,
        "white_win_pct": 100.0 * white_wins / num_games,
        "black_win_pct": 100.0 * black_wins / num_games,
        "white_ppg": total_points_w / num_games,
        "black_ppg": total_points_b / num_games,
        "gammons": gammons,
        "backgammons": backgammons,
    }


def main() -> None:
    print("=== Backgammon Simulator Benchmark ===")
    r1 = run_matchup(RandomAgent(seed=1), RandomAgent(seed=2), num_games=500, base_seed=0)
    print(
        f"Random vs Random ({int(r1['games'])} games): "
        f"{r1['games_per_s']:.1f} games/s | {r1['turns_per_s']:.0f} turns/s | "
        f"avg {r1['avg_turns']:.1f} turns/game | "
        f"W {r1['white_win_pct']:.1f}% / B {r1['black_win_pct']:.1f}%"
    )

    r2 = run_matchup(HeuristicAgent(), RandomAgent(seed=3), num_games=200, base_seed=5000)
    print(
        f"Heuristic (W) vs Random (B) ({int(r2['games'])} games): "
        f"{r2['games_per_s']:.1f} games/s | {r2['turns_per_s']:.0f} turns/s | "
        f"W win {r2['white_win_pct']:.1f}% (ppg {r2['white_ppg']:.2f}) | "
        f"Gammons: {r2['gammons']}, Backgammons: {r2['backgammons']}"
    )


if __name__ == "__main__":
    main()
