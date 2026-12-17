from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from backgammon_ai._core import Board, Game, TurnMove, encode_afterstates

GAMES_DIR = Path("games")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

ALL_DICE: list[tuple[int, int, float]] = [
    (d1, d2, (1.0 / 36.0) if d1 == d2 else (2.0 / 36.0))
    for d1 in range(1, 7)
    for d2 in range(d1, 7)
]


def _validate_game_id(game_id: str) -> None:
    if not SAFE_ID_RE.match(game_id):
        raise ValueError(f"Invalid game_id: {game_id}")


def format_turn_label(turn: TurnMove) -> str:
    if len(turn.moves) == 0:
        return "PASS (aucun coup légal)"
    parts = []
    for m in turn.moves:
        f = "Bar" if m.from_point is None else str(m.from_point + 1)
        t = "Off" if m.to_point is None else str(m.to_point + 1)
        hit = "*" if m.hit else ""
        parts.append(f"{f}→{t}{hit}")
    return "  ".join(parts)


def _serialize_moves(turn: TurnMove) -> list[dict[str, Any]]:
    return [
        {
            "from_point": m.from_point,
            "to_point": m.to_point,
            "die": m.die,
            "hit": m.hit,
        }
        for m in turn.moves
    ]


def _serialize_board(board: Board) -> dict[str, Any]:
    return {
        "points": list(board.points),
        "bar": list(board.bar),
        "borne_off": list(board.borne_off),
        "turn": board.turn,
        "pip_counts": {
            "white": board.pip_count("white"),
            "black": board.pip_count("black"),
        },
    }


def save_game_file(
    game: Game,
    *,
    mode: str,
    white_agent: str,
    black_agent: str,
    games_dir: Path | None = None,
    game_id: str | None = None,
) -> dict[str, Any]:
    target_dir = games_dir if games_dir is not None else GAMES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if game_id is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        game_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
    else:
        _validate_game_id(game_id)

    out = game.outcome()
    outcome_dict = {"winner": out.winner, "points": out.points} if out else None
    game_record = json.loads(game.export_game_json())

    created_at = datetime.now().isoformat(timespec="seconds")
    path = target_dir / f"{game_id}.json"
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            created_at = existing.get("created_at", created_at)
        except Exception:
            pass

    payload = {
        "id": game_id,
        "created_at": created_at,
        "mode": mode,
        "white_agent": white_agent,
        "black_agent": black_agent,
        "turn_count": game.turn_count(),
        "outcome": outcome_dict,
        "game_record": game_record,
        "analysis": None,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "id": game_id,
        "created_at": created_at,
        "mode": mode,
        "white_agent": white_agent,
        "black_agent": black_agent,
        "turn_count": game.turn_count(),
        "outcome": outcome_dict,
        "has_analysis": False,
    }


def list_games(games_dir: Path | None = None) -> list[dict[str, Any]]:
    target_dir = games_dir if games_dir is not None else GAMES_DIR
    if not target_dir.exists():
        return []

    items: list[dict[str, Any]] = []
    for path in target_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            analysis = data.get("analysis")
            luck_summary = None
            if isinstance(analysis, dict) and "summary" in analysis:
                sm = analysis["summary"]
                luck_summary = {
                    "white": sm.get("white", {}).get("total_luck"),
                    "black": sm.get("black", {}).get("total_luck"),
                }
            items.append(
                {
                    "id": data["id"],
                    "created_at": data.get("created_at", ""),
                    "mode": data.get("mode", "human_vs_bot"),
                    "white_agent": data.get("white_agent", "white"),
                    "black_agent": data.get("black_agent", "black"),
                    "turn_count": data.get("turn_count", 0),
                    "outcome": data.get("outcome"),
                    "has_analysis": analysis is not None,
                    "luck": luck_summary,
                }
            )
        except Exception:
            continue

    items.sort(key=lambda x: x["created_at"], reverse=True)
    return items


def load_game_file(game_id: str, games_dir: Path | None = None) -> dict[str, Any]:
    _validate_game_id(game_id)
    target_dir = games_dir if games_dir is not None else GAMES_DIR
    path = target_dir / f"{game_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Game '{game_id}' not found")
    return json.loads(path.read_text(encoding="utf-8"))


def delete_game_file(game_id: str, games_dir: Path | None = None) -> None:
    _validate_game_id(game_id)
    target_dir = games_dir if games_dir is not None else GAMES_DIR
    path = target_dir / f"{game_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Game '{game_id}' not found")
    path.unlink()


def _grade_loss(loss: float) -> tuple[str, str]:
    if loss < 0.02:
        return "best", "Meilleur coup"
    if loss < 0.08:
        return "good", "Bon coup"
    if loss < 0.20:
        return "inaccuracy", "Imprécision"
    return "blunder", "Blunder"


def _terminal_win_points(after: Board, winner_color: str) -> int:
    loser_idx = 1 if winner_color == "white" else 0
    if after.borne_off[loser_idx] > 0:
        return 1
    if after.bar[loser_idx] > 0:
        return 3
    pts = after.points
    if winner_color == "white":
        in_home = any(pts[i] < 0 for i in range(6))
    else:
        in_home = any(pts[i] > 0 for i in range(18, 24))
    return 3 if in_home else 2


def _evaluate_board_with_model(board: Board, model: Any) -> Optional[dict[str, float]]:
    if model is None:
        return None
    import torch
    from backgammon_ai.rl.model import expected_equity, flip_probs

    with torch.no_grad():
        device = next(model.parameters()).device
        x = torch.from_numpy(board.to_features()).to(device)
        probs = model(x)
        if board.turn == "black":
            probs = flip_probs(probs)
        white_win_pct = float((probs[0] + probs[1] + probs[2]).item() * 100.0)
        white_equity = float(expected_equity(probs).item())
        return {
            "white_win_pct": round(white_win_pct, 1),
            "white_equity": round(white_equity, 3),
        }


def _evaluate_candidates_2ply(
    model: Any,
    legal_turns: list[TurnMove],
    played_idx: int,
    active_player: str,
    top_k: int = 8,
) -> dict[int, float]:
    import numpy as np
    import torch
    from backgammon_ai.rl.model import expected_equity

    device = next(model.parameters()).device
    with torch.no_grad():
        x1 = torch.from_numpy(encode_afterstates(legal_turns)).to(device)
        eq1 = expected_equity(model(x1))
        k = min(top_k, len(legal_turns))
        candidates = torch.topk(eq1, k, largest=False).indices.tolist()
        if played_idx not in candidates:
            candidates.append(played_idx)

        chunks: list[np.ndarray] = []
        slices: list[tuple[int, float, int]] = []
        scores: dict[int, float] = {c: 0.0 for c in candidates}

        for cand_idx in candidates:
            after = legal_turns[cand_idx].afterstate
            if after.borne_off[0] == 15 or after.borne_off[1] == 15:
                scores[cand_idx] = float(_terminal_win_points(after, active_player))
                continue
            for d1, d2, prob in ALL_DICE:
                replies = after.legal_turns(d1, d2)
                chunks.append(encode_afterstates(replies))
                slices.append((cand_idx, prob, len(replies)))

        if chunks:
            all_after = torch.from_numpy(np.concatenate(chunks, axis=0)).to(device)
            all_eq = expected_equity(model(all_after))
            pos = 0
            for cand_idx, prob, n in slices:
                worst_for_me = float(all_eq[pos : pos + n].min().item())
                scores[cand_idx] += prob * worst_for_me
                pos += n

    return scores


def _compute_roll_luck(
    model: Any,
    board: Board,
    d1: int,
    d2: int,
    active_player: str,
) -> float:
    """GNU Backgammon roll luck: best equity of actual roll minus expected best equity over all 21 rolls."""
    import numpy as np
    import torch
    from backgammon_ai.rl.model import expected_equity

    actual_pair = (min(d1, d2), max(d1, d2))
    chunks: list[np.ndarray] = []
    roll_entries: list[tuple[tuple[int, int], float, int, Optional[float]]] = []

    for a, b, prob in ALL_DICE:
        turns = board.legal_turns(a, b)
        if not turns:
            roll_entries.append(((a, b), prob, 0, 0.0))
            continue
        term_pts = [
            float(_terminal_win_points(t.afterstate, active_player))
            for t in turns
            if t.afterstate.borne_off[0] == 15 or t.afterstate.borne_off[1] == 15
        ]
        if term_pts and len(term_pts) == len(turns):
            roll_entries.append(((a, b), prob, 0, max(term_pts)))
            continue
        chunks.append(encode_afterstates(turns))
        roll_entries.append(((a, b), prob, len(turns), max(term_pts) if term_pts else None))

    if not chunks:
        return 0.0

    device = next(model.parameters()).device
    with torch.no_grad():
        all_after = torch.from_numpy(np.concatenate(chunks, axis=0)).to(device)
        all_eq = -expected_equity(model(all_after))

    pos = 0
    avg_eq = 0.0
    actual_eq = 0.0
    for pair, prob, n, term_max in roll_entries:
        if n > 0:
            best_roll_eq = float(all_eq[pos : pos + n].max().item())
            pos += n
            if term_max is not None and term_max > best_roll_eq:
                best_roll_eq = term_max
        else:
            best_roll_eq = term_max if term_max is not None else 0.0
        avg_eq += prob * best_roll_eq
        if pair == actual_pair:
            actual_eq = best_roll_eq

    return actual_eq - avg_eq


def _match_played_turn(legal_turns: list[TurnMove], recorded_moves: list[dict[str, Any]]) -> int:
    rec_tuples = [
        (m.get("from"), m.get("to"), m.get("die"), bool(m.get("hit", False)))
        for m in recorded_moves
    ]
    for idx, lt in enumerate(legal_turns):
        lt_tuples = [(m.from_point, m.to_point, m.die, m.hit) for m in lt.moves]
        if lt_tuples == rec_tuples:
            return idx

    rec_pairs = Counter((m.get("from"), m.get("to")) for m in recorded_moves)
    for idx, lt in enumerate(legal_turns):
        lt_pairs = Counter((m.from_point, m.to_point) for m in lt.moves)
        if lt_pairs == rec_pairs:
            return idx

    raise ValueError("Could not match recorded turn moves against legal turns")


def analyze_game_record(
    game_record: dict[str, Any],
    model: Any = None,
    top_k: int = 8,
    top_moves: int = 5,
) -> dict[str, Any]:
    init = game_record["initial_board"]
    board = Board(
        points=init["points"],
        bar=init["bar"],
        borne_off=init["borne_off"],
        turn=init["turn"],
    )

    frames: list[dict[str, Any]] = []
    stats = {
        "white": {"losses": [], "luck": 0.0, "best": 0, "good": 0, "inaccuracy": 0, "blunder": 0},
        "black": {"losses": [], "luck": 0.0, "best": 0, "good": 0, "inaccuracy": 0, "blunder": 0},
    }

    for turn_idx, rec in enumerate(game_record.get("turns", [])):
        d1, d2 = int(rec["dice"][0]), int(rec["dice"][1])
        active_player = board.turn
        legal_turns = board.legal_turns(d1, d2)
        played_idx = _match_played_turn(legal_turns, rec.get("moves", []))
        played_turn = legal_turns[played_idx]

        board_eval = _evaluate_board_with_model(board, model)
        played_info: dict[str, Any] = {
            "label": format_turn_label(played_turn),
            "moves": _serialize_moves(played_turn),
            "equity": None,
            "equity_loss": None,
            "grade": None,
            "grade_label": None,
            "rank": None,
        }
        ranked_top: list[dict[str, Any]] = []
        roll_luck: Optional[float] = None

        if model is not None:
            roll_luck = round(_compute_roll_luck(model, board, d1, d2, active_player), 3)
            stats[active_player]["luck"] += roll_luck

        if model is not None and len(legal_turns) >= 1:
            if len(legal_turns) == 1:
                import torch
                from backgammon_ai.rl.model import expected_equity

                after = played_turn.afterstate
                if after.borne_off[0] == 15 or after.borne_off[1] == 15:
                    eq = float(_terminal_win_points(after, active_player))
                else:
                    with torch.no_grad():
                        device = next(model.parameters()).device
                        x = torch.from_numpy(encode_afterstates([played_turn])).to(device)
                        eq = float(-expected_equity(model(x))[0].item())
                played_info.update(
                    {
                        "equity": round(eq, 3),
                        "equity_loss": 0.0,
                        "grade": "best",
                        "grade_label": "Coup forcé",
                        "rank": 1,
                    }
                )
                ranked_top = [
                    {
                        "rank": 1,
                        "label": played_info["label"],
                        "moves": played_info["moves"],
                        "equity": round(eq, 3),
                        "equity_loss": 0.0,
                        "is_played": True,
                    }
                ]
            else:
                scores = _evaluate_candidates_2ply(
                    model, legal_turns, played_idx, active_player, top_k=top_k
                )
                sorted_cands = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
                best_eq = sorted_cands[0][1]
                played_eq = scores[played_idx]
                loss = max(0.0, best_eq - played_eq)
                grade, grade_label = _grade_loss(loss)

                played_rank = next(
                    r for r, (c_idx, _) in enumerate(sorted_cands, start=1) if c_idx == played_idx
                )
                played_info.update(
                    {
                        "equity": round(played_eq, 3),
                        "equity_loss": round(loss, 3),
                        "grade": grade,
                        "grade_label": grade_label,
                        "rank": played_rank,
                    }
                )

                p_stats = stats[active_player]
                p_stats["losses"].append(loss)
                p_stats[grade] += 1

                for r, (c_idx, eq) in enumerate(sorted_cands[:top_moves], start=1):
                    t_obj = legal_turns[c_idx]
                    ranked_top.append(
                        {
                            "rank": r,
                            "label": format_turn_label(t_obj),
                            "moves": _serialize_moves(t_obj),
                            "equity": round(eq, 3),
                            "equity_loss": round(max(0.0, best_eq - eq), 3),
                            "is_played": c_idx == played_idx,
                        }
                    )
                if played_rank > top_moves:
                    ranked_top.append(
                        {
                            "rank": played_rank,
                            "label": played_info["label"],
                            "moves": played_info["moves"],
                            "equity": round(played_eq, 3),
                            "equity_loss": round(loss, 3),
                            "is_played": True,
                        }
                    )

        frames.append(
            {
                "turn_index": turn_idx,
                "turn_number": rec.get("turn_number", turn_idx + 1),
                "player": active_player,
                "dice": [d1, d2],
                "board": _serialize_board(board),
                "eval": board_eval,
                "luck": roll_luck,
                "played_move": played_info,
                "top_moves": ranked_top,
                "is_final": False,
            }
        )
        board = played_turn.afterstate

    # Final board state after all recorded turns
    if board.borne_off[0] == 15:
        pts = _terminal_win_points(board, "white")
        final_eval = {"white_win_pct": 100.0, "white_equity": float(pts)}
    elif board.borne_off[1] == 15:
        pts = _terminal_win_points(board, "black")
        final_eval = {"white_win_pct": 0.0, "white_equity": -float(pts)}
    else:
        final_eval = _evaluate_board_with_model(board, model)

    frames.append(
        {
            "turn_index": len(frames),
            "turn_number": len(frames) + 1,
            "player": board.turn,
            "dice": None,
            "board": _serialize_board(board),
            "eval": final_eval,
            "luck": None,
            "played_move": None,
            "top_moves": [],
            "is_final": True,
        }
    )

    summary: dict[str, Any] = {}
    for color in ("white", "black"):
        s = stats[color]
        n = len(s["losses"])
        avg_loss = (sum(s["losses"]) / n) if n > 0 else 0.0
        accuracy = round(100.0 * math.exp(-3.5 * avg_loss), 1) if (model is not None and n > 0) else None
        summary[color] = {
            "moves_analyzed": n,
            "avg_equity_loss": round(avg_loss, 3),
            "accuracy_pct": accuracy,
            "total_luck": round(s["luck"], 3) if model is not None else None,
            "best": s["best"],
            "good": s["good"],
            "inaccuracy": s["inaccuracy"],
            "blunder": s["blunder"],
        }

    return {
        "frames": frames,
        "summary": summary,
        "ply": 2 if model is not None else 0,
    }


def get_or_create_review(
    game_id: str,
    model: Any = None,
    force: bool = False,
    games_dir: Path | None = None,
) -> dict[str, Any]:
    target_dir = games_dir if games_dir is not None else GAMES_DIR
    data = load_game_file(game_id, games_dir=target_dir)

    if data.get("analysis") is None or force:
        data["analysis"] = analyze_game_record(data["game_record"], model=model)
        path = target_dir / f"{game_id}.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    return {
        "id": data["id"],
        "created_at": data.get("created_at", ""),
        "mode": data.get("mode", "human_vs_bot"),
        "white_agent": data.get("white_agent", "white"),
        "black_agent": data.get("black_agent", "black"),
        "turn_count": data.get("turn_count", 0),
        "outcome": data.get("outcome"),
        "analysis": data["analysis"],
    }
