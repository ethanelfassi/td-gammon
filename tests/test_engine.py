import json
import numpy as np
from fastapi.testclient import TestClient

from backgammon_ai import (
    Board,
    Game,
    HeuristicAgent,
    RandomAgent,
    encode_afterstates,
)
from backgammon_ai.server import app


def test_features_shape_and_dtype():
    b = Board.initial()
    feat = b.to_features()
    assert isinstance(feat, np.ndarray)
    assert feat.shape == (198,)
    assert feat.dtype == np.float32
    assert feat[196] == 1.0 and feat[197] == 0.0

    g = Game(seed=7)
    g.roll_dice()
    turns = g.legal_turns()
    assert len(turns) > 0
    batch = encode_afterstates(turns)
    assert batch.shape == (len(turns), 198)
    assert batch.dtype == np.float32


def test_100_random_games_conservation():
    agent = RandomAgent(seed=123)
    for seed in range(100):
        g = Game(seed=seed)
        turns_played = 0
        while not g.is_over():
            g.roll_dice()
            turns = g.legal_turns()
            assert len(turns) >= 1
            idx = agent.select_turn(g, turns)
            g.apply_turn(idx)
            turns_played += 1
            b = g.board()
            assert b.checker_count("white") == 15
            assert b.checker_count("black") == 15
            assert turns_played < 2000

        out = g.outcome()
        assert out is not None
        assert out.winner in ("white", "black")
        assert out.points in (1, 2, 3)


def test_json_round_trip():
    g = Game(seed=99)
    agent = RandomAgent(seed=5)
    for _ in range(10):
        if g.is_over():
            break
        g.roll_dice()
        turns = g.legal_turns()
        g.apply_turn(agent.select_turn(g, turns))

    pos_str = g.export_position_json()
    pos_data = json.loads(pos_str)
    assert "board" in pos_data
    g_pos = Game.from_position_json(pos_str, seed=1)
    assert g_pos.board() == g.board()

    game_str = g.export_game_json()
    g_full = Game.from_game_json(game_str, seed=1)
    assert g_full.board() == g.board()
    assert g_full.turn_count() == g.turn_count()


def test_heuristic_beats_random():
    heur = HeuristicAgent()
    rand = RandomAgent(seed=77)
    wins = 0
    num_games = 50
    for i in range(num_games):
        g = Game(seed=2000 + i)
        while not g.is_over():
            g.roll_dice()
            turns = g.legal_turns()
            agent = heur if g.board().turn == "white" else rand
            g.apply_turn(agent.select_turn(g, turns))
        if g.outcome().winner == "white":
            wins += 1

    win_rate = wins / num_games
    assert win_rate > 0.65, f"Expected heuristic win rate > 0.65, got {win_rate:.2f}"


def test_fastapi_endpoints():
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200
    assert "Backgammon AI" in r.text

    r = client.post(
        "/api/new-game",
        json={
            "mode": "human_vs_bot",
            "white_agent": "human",
            "black_agent": "heuristic",
            "seed": 42,
        },
    )
    assert r.status_code == 200
    state = r.json()
    assert state["turn"] == "white"
    assert state["dice"] is None

    r = client.post("/api/roll")
    assert r.status_code == 200
    state = r.json()
    assert state["dice"] is not None
    assert len(state["legal_turns"]) >= 1

    r = client.post("/api/move", json={"turn_index": 0})
    assert r.status_code == 200
    state = r.json()
    assert state["turn"] == "black"
    assert state["is_bot_turn"] is True

    r = client.post("/api/move", json={"bot_step": True})
    assert r.status_code == 200
    state = r.json()
    assert state["turn"] == "white"

    r = client.get("/api/export")
    assert r.status_code == 200
    exported = r.json()
    assert "position_json" in exported and "game_json" in exported

    r = client.post(
        "/api/import",
        json={"kind": "game", "payload": exported["game_json"], "seed": 42},
    )
    assert r.status_code == 200
    assert r.json()["turn_count"] == 2


def test_game_history_and_2ply_review(tmp_path, monkeypatch):
    import backgammon_ai.review as review_mod

    monkeypatch.setattr(review_mod, "GAMES_DIR", tmp_path)
    client = TestClient(app)

    r = client.post(
        "/api/new-game",
        json={
            "mode": "human_vs_bot",
            "white_agent": "human",
            "black_agent": "heuristic",
            "seed": 11,
        },
    )
    assert r.status_code == 200

    # Play 2 turns (1 human, 1 bot)
    client.post("/api/roll")
    assert client.post("/api/move", json={"turn_index": 0}).status_code == 200
    assert client.post("/api/move", json={"bot_step": True}).status_code == 200

    # Save and list
    save_res = client.post("/api/games/save")
    assert save_res.status_code == 200
    game_id = save_res.json()["id"]

    list_res = client.get("/api/games")
    assert list_res.status_code == 200
    games = list_res.json()["games"]
    assert len(games) == 1
    assert games[0]["id"] == game_id
    assert games[0]["has_analysis"] is False

    # Review (2-ply if td_best.pt is available, else 0-ply fallback)
    rev_res = client.get(f"/api/games/{game_id}/review")
    assert rev_res.status_code == 200
    rev = rev_res.json()
    analysis = rev["analysis"]
    assert len(analysis["frames"]) == 3  # 2 turns + final frame
    assert "summary" in analysis and "white" in analysis["summary"]

    if analysis["ply"] == 2:
        assert analysis["summary"]["white"]["total_luck"] is not None
        assert analysis["summary"]["black"]["total_luck"] is not None
        for f in analysis["frames"][:-1]:
            assert f["luck"] is not None
            tops = f["top_moves"]
            assert len(tops) >= 1
            # Top-k moves (before optional out-of-top-k played move) must be sorted descending
            top_k_eqs = [m["equity"] for m in tops[:5]]
            assert top_k_eqs == sorted(top_k_eqs, reverse=True)

    # Second call uses cache
    list_res2 = client.get("/api/games")
    assert list_res2.json()["games"][0]["has_analysis"] is True

    # Delete
    del_res = client.delete(f"/api/games/{game_id}")
    assert del_res.status_code == 200
    assert client.get("/api/games").json()["games"] == []


def test_closed_out_auto_skip():
    client = TestClient(app)
    # Build a position where White has 1 checker on bar and Black blocks points 18..23
    points = [0] * 24
    points[5] = 14
    for i in range(18, 24):
        points[i] = -2
    points[17] = -3
    snap = {
        "board": {
            "points": points,
            "bar": [1, 0],
            "borne_off": [0, 0],
            "turn": "white",
        },
        "dice": None,
    }
    res = client.post(
        "/api/import",
        json={"kind": "position", "payload": json.dumps(snap), "seed": 1},
    )
    assert res.status_code == 200
    state = res.json()
    # White was closed out, so turn should auto-skip to Black
    assert state["turn"] == "black"
    assert state["last_turn"]["label"] == "PASS auto (plateau fermé)"
