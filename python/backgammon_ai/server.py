from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backgammon_ai._core import Board, Game, TurnMove, encode_afterstates
from backgammon_ai.agents import Agent, HeuristicAgent, RandomAgent
from backgammon_ai.review import (
    delete_game_file,
    get_or_create_review,
    list_games,
    save_game_file,
)

STATIC_DIR = Path(__file__).parent / "static"
TD_CHECKPOINT_PATH = Path("checkpoints/td_best.pt")

app = FastAPI(title="Backgammon AI Simulator")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_EVAL_CACHE: dict[str, object] = {"mtime": None, "model": None}


def _get_eval_model():
    """Load and cache the 6-class TD-Gammon model from checkpoints/td_best.pt if available."""
    if not TD_CHECKPOINT_PATH.exists():
        return None
    mtime = TD_CHECKPOINT_PATH.stat().st_mtime
    if _EVAL_CACHE["mtime"] == mtime:
        return _EVAL_CACHE["model"]
    try:
        from backgammon_ai.rl.td_agent import TDGammonAgent

        agent = TDGammonAgent.from_checkpoint(str(TD_CHECKPOINT_PATH))
        _EVAL_CACHE["mtime"] = mtime
        _EVAL_CACHE["model"] = agent.model
        return agent.model
    except (ImportError, RuntimeError, ValueError):
        _EVAL_CACHE["mtime"] = mtime
        _EVAL_CACHE["model"] = None
        return None


def _evaluate_board(board: Board) -> Optional[dict]:
    model = _get_eval_model()
    if model is None:
        return None
    try:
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
    except Exception:
        return None


def _analyze_human_move(turns: list[TurnMove], chosen_idx: int) -> Optional[dict]:
    if len(turns) <= 1:
        return None
    model = _get_eval_model()
    if model is None:
        return None
    try:
        import torch
        from backgammon_ai.rl.model import expected_equity

        with torch.no_grad():
            device = next(model.parameters()).device
            x = torch.from_numpy(encode_afterstates(turns)).to(device)
            opp_probs = model(x)
            my_equities = -expected_equity(opp_probs)

        best_idx = int(torch.argmax(my_equities).item())
        best_eq = float(my_equities[best_idx].item())
        chosen_eq = float(my_equities[chosen_idx].item())
        loss = max(0.0, best_eq - chosen_eq)

        if loss < 0.02:
            grade, label = "best", "Meilleur coup"
        elif loss < 0.08:
            grade, label = "good", "Bon coup"
        elif loss < 0.20:
            grade, label = "inaccuracy", "Imprécision"
        else:
            grade, label = "blunder", "Blunder"

        return {
            "grade": grade,
            "label": label,
            "equity_loss": round(loss, 3),
            "best_move_label": _format_move_label(turns[best_idx]),
            "played_label": _format_move_label(turns[chosen_idx]),
        }
    except Exception:
        return None


def _make_agent(kind: str) -> Optional[Agent]:
    k = kind.lower()
    if k == "human":
        return None
    if k == "random":
        return RandomAgent()
    if k == "heuristic":
        return HeuristicAgent()
    if k in ("td_gammon", "td_gammon_2ply"):
        if not TD_CHECKPOINT_PATH.exists():
            raise ValueError(f"Checkpoint introuvable: {TD_CHECKPOINT_PATH}")
        try:
            from backgammon_ai.rl.td_agent import TDGammon2PlyAgent, TDGammonAgent
        except ImportError as exc:
            raise ValueError("PyTorch non installé (lancez: uv sync --extra rl)") from exc
        try:
            if k == "td_gammon_2ply":
                return TDGammon2PlyAgent.from_checkpoint(str(TD_CHECKPOINT_PATH), top_k=8)
            return TDGammonAgent.from_checkpoint(str(TD_CHECKPOINT_PATH))
        except RuntimeError as exc:
            raise ValueError(
                "Checkpoint incompatible avec le modèle 6 sorties (ré-entraînez avec train.py)"
            ) from exc
    raise ValueError(f"Unknown agent kind: {kind}")


class SessionState:
    def __init__(self) -> None:
        self.game: Game = Game(seed=42)
        self.mode: str = "human_vs_bot"
        self.white_kind: str = "human"
        self.black_kind: str = "heuristic"
        self.agents: dict[str, Optional[Agent]] = {
            "white": None,
            "black": HeuristicAgent(),
        }
        self.last_turn_summary: Optional[dict] = None
        self.last_analysis: Optional[dict] = None
        self.saved_game_id: Optional[str] = None

    def reset(
        self,
        mode: str = "human_vs_bot",
        white_agent: str = "human",
        black_agent: str = "heuristic",
        seed: int = 42,
    ) -> None:
        self.game = Game(seed=seed)
        self.mode = mode
        if mode == "human_vs_bot":
            white_agent = "human" if white_agent == "human" else white_agent
            if black_agent == "human" and white_agent == "human":
                black_agent = "heuristic"
        elif mode == "bot_vs_bot":
            if white_agent == "human":
                white_agent = "heuristic"
            if black_agent == "human":
                black_agent = "random"
        elif mode == "human_vs_human":
            white_agent = "human"
            black_agent = "human"

        self.white_kind = white_agent
        self.black_kind = black_agent
        self.agents = {
            "white": _make_agent(white_agent),
            "black": _make_agent(black_agent),
        }
        self.last_turn_summary = None
        self.last_analysis = None
        self.saved_game_id = None


SESSION = SessionState()


def _format_move_label(turn: TurnMove) -> str:
    if len(turn.moves) == 0:
        return "PASS (aucun coup légal)"
    parts = []
    for m in turn.moves:
        f = "Bar" if m.from_point is None else str(m.from_point + 1)
        t = "Off" if m.to_point is None else str(m.to_point + 1)
        hit = "*" if m.hit else ""
        parts.append(f"{f}→{t}{hit}")
    return "  ".join(parts)


def _serialize_state() -> dict:
    g = SESSION.game
    b = g.board()
    turns = g.legal_turns()
    outcome = g.outcome()

    serialized_turns = []
    for idx, t in enumerate(turns):
        serialized_turns.append(
            {
                "index": idx,
                "label": _format_move_label(t),
                "moves": [
                    {
                        "from_point": m.from_point,
                        "to_point": m.to_point,
                        "die": m.die,
                        "hit": m.hit,
                    }
                    for m in t.moves
                ],
            }
        )

    active_agent = SESSION.agents[b.turn]
    return {
        "points": list(b.points),
        "bar": list(b.bar),
        "borne_off": list(b.borne_off),
        "turn": b.turn,
        "pip_counts": {
            "white": b.pip_count("white"),
            "black": b.pip_count("black"),
        },
        "dice": list(g.current_dice()) if g.current_dice() is not None else None,
        "legal_turns": serialized_turns,
        "is_over": g.is_over(),
        "outcome": (
            {"winner": outcome.winner, "points": outcome.points}
            if outcome is not None
            else None
        ),
        "turn_count": g.turn_count(),
        "mode": SESSION.mode,
        "white_agent": SESSION.white_kind,
        "black_agent": SESSION.black_kind,
        "is_bot_turn": active_agent is not None and not g.is_over(),
        "last_turn": SESSION.last_turn_summary,
        "eval": _evaluate_board(b),
        "last_analysis": SESSION.last_analysis,
        "saved_game_id": SESSION.saved_game_id,
    }


class NewGameRequest(BaseModel):
    mode: Literal["human_vs_bot", "bot_vs_bot", "human_vs_human"] = "human_vs_bot"
    white_agent: Literal[
        "human", "random", "heuristic", "td_gammon", "td_gammon_2ply"
    ] = "human"
    black_agent: Literal[
        "human", "random", "heuristic", "td_gammon", "td_gammon_2ply"
    ] = "heuristic"
    seed: int = 42


class MoveRequest(BaseModel):
    turn_index: Optional[int] = None
    bot_step: bool = False


class ImportRequest(BaseModel):
    kind: Literal["position", "game"] = "position"
    payload: str
    seed: int = 42


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/state")
def get_state() -> dict:
    return _serialize_state()


@app.post("/api/new-game")
def new_game(req: NewGameRequest) -> dict:
    try:
        SESSION.reset(
            mode=req.mode,
            white_agent=req.white_agent,
            black_agent=req.black_agent,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _serialize_state()


@app.post("/api/roll")
def roll_dice() -> dict:
    if SESSION.game.is_over():
        raise HTTPException(status_code=400, detail="Game is already over")
    if SESSION.game.current_dice() is None:
        SESSION.game.roll_dice()
    return _serialize_state()


@app.post("/api/move")
def make_move(req: MoveRequest) -> dict:
    g = SESSION.game
    if g.is_over():
        raise HTTPException(status_code=400, detail="Game is already over")

    if req.bot_step:
        if g.current_dice() is None:
            g.roll_dice()
        turns = g.legal_turns()
        active_player = g.board().turn
        agent = SESSION.agents[active_player]
        if agent is None:
            raise HTTPException(status_code=400, detail="Current turn belongs to a human")
        idx = agent.select_turn(g, turns)
        chosen = turns[idx]
        dice = list(g.current_dice())
        SESSION.last_turn_summary = {
            "player": active_player,
            "dice": dice,
            "label": _format_move_label(chosen),
            "moves": [
                {
                    "from_point": m.from_point,
                    "to_point": m.to_point,
                    "die": m.die,
                    "hit": m.hit,
                }
                for m in chosen.moves
            ],
        }
        g.apply_turn(idx)
        _auto_skip_closed_out()
        _auto_save_if_needed()
        return _serialize_state()

    if req.turn_index is None:
        raise HTTPException(status_code=400, detail="turn_index or bot_step=true required")
    if g.current_dice() is None:
        raise HTTPException(status_code=400, detail="Roll dice first")

    turns = g.legal_turns()
    if req.turn_index < 0 or req.turn_index >= len(turns):
        raise HTTPException(status_code=400, detail="turn_index out of bounds")
    chosen = turns[req.turn_index]
    active_player = g.board().turn
    dice = list(g.current_dice())
    analysis = _analyze_human_move(turns, req.turn_index)

    try:
        g.apply_turn(req.turn_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    SESSION.last_analysis = analysis
    SESSION.last_turn_summary = {
        "player": active_player,
        "dice": dice,
        "label": _format_move_label(chosen),
        "moves": [
            {
                "from_point": m.from_point,
                "to_point": m.to_point,
                "die": m.die,
                "hit": m.hit,
            }
            for m in chosen.moves
        ],
    }
    _auto_skip_closed_out()
    _auto_save_if_needed()
    return _serialize_state()


@app.get("/api/export")
def export_json() -> dict:
    return {
        "position_json": SESSION.game.export_position_json(),
        "game_json": SESSION.game.export_game_json(),
    }


@app.post("/api/import")
def import_json(req: ImportRequest) -> dict:
    try:
        if req.kind == "position":
            SESSION.game = Game.from_position_json(req.payload, seed=req.seed)
        else:
            SESSION.game = Game.from_game_json(req.payload, seed=req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    SESSION.last_turn_summary = None
    SESSION.last_analysis = None
    SESSION.saved_game_id = None
    _auto_skip_closed_out()
    return _serialize_state()


def _is_closed_out(board: Board) -> bool:
    """True when active player has a checker on the bar and all 6 entry points are blocked."""
    if board.turn == "white":
        return board.bar[0] > 0 and all(board.points[i] <= -2 for i in range(18, 24))
    return board.bar[1] > 0 and all(board.points[i] >= 2 for i in range(0, 6))


def _auto_skip_closed_out() -> None:
    """If the active player is closed out on the bar, automatically pass their turn."""
    g = SESSION.game
    if g.is_over():
        return
    b = g.board()
    if not _is_closed_out(b):
        return
    # Guard against mutual closed-out stalemate
    opp_closed = (
        (b.bar[1] > 0 and all(b.points[i] >= 2 for i in range(0, 6)))
        if b.turn == "white"
        else (b.bar[0] > 0 and all(b.points[i] <= -2 for i in range(18, 24)))
    )
    if opp_closed:
        return
    skipped_player = b.turn
    g.set_dice(1, 1)
    g.apply_turn(0)
    SESSION.last_turn_summary = {
        "player": skipped_player,
        "dice": None,
        "label": "PASS auto (plateau fermé)",
        "moves": [],
    }


def _involves_human() -> bool:
    return SESSION.white_kind == "human" or SESSION.black_kind == "human"


def _auto_save_if_needed() -> None:
    if SESSION.game.is_over() and _involves_human() and SESSION.saved_game_id is None:
        meta = save_game_file(
            SESSION.game,
            mode=SESSION.mode,
            white_agent=SESSION.white_kind,
            black_agent=SESSION.black_kind,
        )
        SESSION.saved_game_id = meta["id"]


@app.post("/api/games/save")
def save_current_game() -> dict:
    meta = save_game_file(
        SESSION.game,
        mode=SESSION.mode,
        white_agent=SESSION.white_kind,
        black_agent=SESSION.black_kind,
        game_id=SESSION.saved_game_id,
    )
    SESSION.saved_game_id = meta["id"]
    return meta


@app.get("/api/games")
def get_saved_games() -> dict:
    return {"games": list_games()}


@app.get("/api/games/{game_id}/review")
def review_saved_game(game_id: str, force: bool = False) -> dict:
    try:
        return get_or_create_review(game_id, model=_get_eval_model(), force=force)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/games/{game_id}")
def remove_saved_game(game_id: str) -> dict:
    try:
        delete_game_file(game_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if SESSION.saved_game_id == game_id:
        SESSION.saved_game_id = None
    return {"deleted": game_id}
