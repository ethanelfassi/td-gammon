from __future__ import annotations

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from backgammon_ai._core import Board, Game, encode_afterstates
from backgammon_ai.agents import Agent, HeuristicAgent, RandomAgent
from backgammon_ai.benchmark import run_matchup
from backgammon_ai.rl.model import (
    TDGammonNet,
    expected_equity,
    flip_probs,
    outcome_to_target,
)
from backgammon_ai.rl.td_agent import TDGammonAgent


def save_checkpoint(
    model: TDGammonNet,
    path: Path,
    input_dim: int,
    hidden_dim: int,
    episode: int,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "episode": episode,
        },
        path,
    )


def collect_batch_episodes(
    model: TDGammonNet,
    batch_size: int,
    seed_base: int,
    device: str,
) -> tuple[list[Game], list[list[tuple[np.ndarray, torch.Tensor]]]]:
    """Play `batch_size` self-play games in parallel using batched PyTorch inference."""
    games = [Game(seed=seed_base + i) for i in range(batch_size)]
    trajectories: list[list[tuple[np.ndarray, torch.Tensor]]] = [[] for _ in range(batch_size)]
    active = list(range(batch_size))

    model.eval()
    while active:
        states_t: list[np.ndarray] = []
        chunks: list[np.ndarray] = []
        sizes: list[int] = []

        for i in active:
            g = games[i]
            states_t.append(g.board().to_features())
            g.roll_dice()
            turns = g.legal_turns()
            chunks.append(encode_afterstates(turns))
            sizes.append(len(turns))

        all_after = torch.from_numpy(np.concatenate(chunks, axis=0)).to(device)
        with torch.no_grad():
            all_probs = model(all_after)
            all_eq = expected_equity(all_probs)

        pos = 0
        next_active: list[int] = []
        for k, i in enumerate(active):
            n = sizes[k]
            idx = int(torch.argmin(all_eq[pos : pos + n]).item())
            chosen_probs = all_probs[pos + idx].cpu()
            trajectories[i].append((states_t[k], chosen_probs))
            games[i].apply_turn(idx)
            pos += n
            if not games[i].is_over():
                next_active.append(i)
        active = next_active

    return games, trajectories


def compute_lambda_returns(
    games: list[Game],
    trajectories: list[list[tuple[np.ndarray, torch.Tensor]]],
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute backward-pass TD(lambda) target distributions for a batch of finished games."""
    all_states: list[np.ndarray] = []
    all_targets: list[torch.Tensor] = []

    for game, traj in zip(games, trajectories):
        outcome = game.outcome()
        if outcome is None or not traj:
            continue

        # The player who took the final turn (traj[-1]) just won with `outcome.points`.
        g = torch.tensor(outcome_to_target(outcome.points, won=True), dtype=torch.float32)
        game_targets: list[torch.Tensor] = [torch.empty(6)] * len(traj)
        game_targets[-1] = g

        for t in range(len(traj) - 2, -1, -1):
            _, next_probs = traj[t]
            # Flip both next_probs and g because consecutive turns alternate players.
            g = (1.0 - lam) * flip_probs(next_probs) + lam * flip_probs(g)
            game_targets[t] = g

        for (s_t, _), tgt_t in zip(traj, game_targets):
            all_states.append(s_t)
            all_targets.append(tgt_t)

    states_tensor = torch.from_numpy(np.stack(all_states, axis=0))
    targets_tensor = torch.stack(all_targets, dim=0)
    return states_tensor, targets_tensor


def update_model(
    model: TDGammonNet,
    optimizer: torch.optim.Optimizer,
    states: torch.Tensor,
    targets: torch.Tensor,
    mini_batch_size: int,
    device: str,
) -> float:
    """Run one epoch of mini-batch cross-entropy updates on (states, targets)."""
    model.train()
    n = states.size(0)
    perm = torch.randperm(n)
    total_loss = 0.0
    num_batches = 0

    for start in range(0, n, mini_batch_size):
        idx = perm[start : start + mini_batch_size]
        s_b = states[idx].to(device)
        t_b = targets[idx].to(device)

        logits = model.forward_logits(s_b)
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(t_b * log_probs).sum(dim=-1).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


def evaluate_balanced(
    agent: Agent,
    opponent: Agent,
    num_games: int,
    base_seed: int,
) -> dict[str, float]:
    """Evaluate `agent` playing half as White and half as Black."""
    half = max(1, num_games // 2)
    as_white = run_matchup(agent, opponent, num_games=half, base_seed=base_seed)
    as_black = run_matchup(opponent, agent, num_games=half, base_seed=base_seed + half)

    win_pct = 0.5 * (as_white["white_win_pct"] + as_black["black_win_pct"])
    net_ppg_w = as_white["white_ppg"] - as_white["black_ppg"]
    net_ppg_b = as_black["black_ppg"] - as_black["white_ppg"]
    net_ppg = 0.5 * (net_ppg_w + net_ppg_b)
    return {"win_pct": win_pct, "net_ppg": net_ppg}


def train(
    num_episodes: int = 5000,
    parallel_games: int = 32,
    mini_batch_size: int = 64,
    lr: float = 3e-3,
    min_lr: float = 3e-4,
    lam: float = 0.7,
    eval_every: int = 512,
    eval_games: int = 100,
    hidden_dim: int = 128,
    checkpoint_dir: str = "checkpoints",
    device: str = "cpu",
    resume: str | None = None,
    log_dir: str = "runs",
    run_name: str | None = None,
) -> None:
    input_dim = 198
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_episode = 0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            input_dim = int(ckpt.get("input_dim", input_dim))
            hidden_dim = int(ckpt.get("hidden_dim", hidden_dim))
            start_episode = int(ckpt.get("episode", 0))
            model = TDGammonNet(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model = TDGammonNet(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
            model.load_state_dict(ckpt)
        print(f"Resumed from {resume} (starting after episode {start_episode})")
    else:
        model = TDGammonNet(input_dim=input_dim, hidden_dim=hidden_dim).to(device)

    if run_name is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"td6_h{hidden_dim}_lr{lr}_lam{lam}_{stamp}"

    tb_path = Path(log_dir) / run_name
    writer = SummaryWriter(log_dir=str(tb_path))
    print(f"TensorBoard logging to: {tb_path}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_batches = max(1, math.ceil(num_episodes / parallel_games))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_batches, eta_min=min_lr
    )

    agent = TDGammonAgent(model)
    best_score = (-999.0, -1.0)
    t_start = time.perf_counter()

    loss_sum = 0.0
    loss_count = 0
    turns_sum = 0
    ep_count = 0
    next_eval = eval_every

    try:
        for batch_start in range(0, num_episodes, parallel_games):
            batch_n = min(parallel_games, num_episodes - batch_start)
            seed_base = start_episode + batch_start

            games, trajectories = collect_batch_episodes(model, batch_n, seed_base, device)
            states, targets = compute_lambda_returns(games, trajectories, lam)
            batch_loss = update_model(
                model, optimizer, states, targets, mini_batch_size, device
            )
            scheduler.step()

            loss_sum += batch_loss
            loss_count += 1
            turns_sum += sum(g.turn_count() for g in games)
            ep_count += batch_n

            ep_num = batch_start + batch_n
            if ep_num >= next_eval or ep_num >= num_episodes:
                while next_eval <= ep_num:
                    next_eval += eval_every

                model.eval()
                vs_rand = evaluate_balanced(
                    agent, RandomAgent(seed=10), num_games=eval_games, base_seed=10_000
                )
                vs_heur = evaluate_balanced(
                    agent, HeuristicAgent(), num_games=eval_games, base_seed=20_000
                )

                elapsed = time.perf_counter() - t_start
                ep_per_s = ep_num / elapsed
                global_step = start_episode + ep_num
                current_lr = optimizer.param_groups[0]["lr"]

                with torch.no_grad():
                    init_probs = model(
                        torch.from_numpy(Board.initial().to_features()).to(device)
                    )
                    eq_init = float(expected_equity(init_probs).item())

                avg_loss = loss_sum / max(1, loss_count)
                avg_turns = turns_sum / max(1, ep_count)

                writer.add_scalar("train/loss", avg_loss, global_step=global_step)
                writer.add_scalar("train/lr", current_lr, global_step=global_step)
                writer.add_scalar("train/avg_game_turns", avg_turns, global_step=global_step)
                writer.add_scalar("train/equity_initial", eq_init, global_step=global_step)
                writer.add_scalar("eval/win_vs_random", vs_rand["win_pct"], global_step=global_step)
                writer.add_scalar(
                    "eval/win_vs_heuristic", vs_heur["win_pct"], global_step=global_step
                )
                writer.add_scalar(
                    "eval/net_ppg_vs_random", vs_rand["net_ppg"], global_step=global_step
                )
                writer.add_scalar(
                    "eval/net_ppg_vs_heuristic", vs_heur["net_ppg"], global_step=global_step
                )
                writer.add_scalar("perf/episodes_per_sec", ep_per_s, global_step=global_step)
                writer.flush()

                loss_sum = 0.0
                loss_count = 0
                turns_sum = 0
                ep_count = 0

                print(
                    f"[Ep {ep_num:>6}/{num_episodes} | step {global_step}] "
                    f"{ep_per_s:5.1f} ep/s | loss {avg_loss:.4f} | "
                    f"vs Rand: {vs_rand['win_pct']:5.1f}% ({vs_rand['net_ppg']:+.2f} ppg) | "
                    f"vs Heur: {vs_heur['win_pct']:5.1f}% ({vs_heur['net_ppg']:+.2f} ppg)"
                )

                save_checkpoint(
                    model, ckpt_dir / "td_latest.pt", input_dim, hidden_dim, global_step
                )
                score = (vs_heur["net_ppg"], vs_heur["win_pct"])
                if score > best_score:
                    best_score = score
                    save_checkpoint(
                        model, ckpt_dir / "td_best.pt", input_dim, hidden_dim, global_step
                    )
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 6-class TD-Gammon via batched self-play")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--parallel-games", type=int, default=32)
    parser.add_argument("--mini-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min-lr", type=float, default=3e-4)
    parser.add_argument("--lam", type=float, default=0.7)
    parser.add_argument("--eval-every", type=int, default=512)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="checkpoints/td_best.pt",
        default=None,
        help="Resume training from a checkpoint (defaults to checkpoints/td_best.pt)",
    )
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    train(
        num_episodes=args.episodes,
        parallel_games=args.parallel_games,
        mini_batch_size=args.mini_batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        lam=args.lam,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        hidden_dim=args.hidden_dim,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        resume=args.resume,
        log_dir=args.log_dir,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
