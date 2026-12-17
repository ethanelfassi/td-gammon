mod nn;

use backgammon_core::{
    encode_tesauro, generate_legal_turns, Board, CheckerMove, GameRecord, GameState, Player,
    TurnMove,
};
use nn::{heuristic_select, terminal_win_points, MlpNet};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct PipCounts {
    white: u16,
    black: u16,
}

#[derive(Serialize)]
struct MoveDto {
    from_point: Option<u8>,
    to_point: Option<u8>,
    die: u8,
    hit: bool,
}

#[derive(Serialize)]
struct TurnDto {
    index: usize,
    label: String,
    moves: Vec<MoveDto>,
}

#[derive(Serialize)]
struct LastTurnDto {
    player: Player,
    dice: Option<[u8; 2]>,
    label: String,
    moves: Vec<MoveDto>,
}

#[derive(Serialize)]
struct EvalDto {
    white_win_pct: f32,
    white_equity: f32,
}

#[derive(Serialize)]
struct AnalysisDto {
    grade: String,
    label: String,
    equity_loss: f32,
    best_move_label: String,
    played_label: String,
}

#[derive(Serialize)]
struct OutcomeDto {
    winner: Player,
    points: u8,
}

#[derive(Serialize)]
struct StateDto {
    points: [i8; 24],
    bar: [u8; 2],
    borne_off: [u8; 2],
    turn: Player,
    pip_counts: PipCounts,
    dice: Option<[u8; 2]>,
    legal_turns: Vec<TurnDto>,
    is_over: bool,
    outcome: Option<OutcomeDto>,
    turn_count: usize,
    mode: String,
    white_agent: String,
    black_agent: String,
    is_bot_turn: bool,
    last_turn: Option<LastTurnDto>,
    eval: Option<EvalDto>,
    last_analysis: Option<AnalysisDto>,
}

#[derive(Serialize)]
struct BoardSnapDto {
    points: [i8; 24],
    bar: [u8; 2],
    borne_off: [u8; 2],
    turn: Player,
    pip_counts: PipCounts,
}

#[derive(Serialize)]
struct PlayedMoveReviewDto {
    label: String,
    moves: Vec<MoveDto>,
    equity: Option<f32>,
    equity_loss: Option<f32>,
    grade: Option<String>,
    grade_label: Option<String>,
    rank: Option<usize>,
}

#[derive(Serialize)]
struct TopMoveReviewDto {
    rank: usize,
    label: String,
    moves: Vec<MoveDto>,
    equity: f32,
    equity_loss: f32,
    is_played: bool,
}

#[derive(Serialize)]
struct ReviewFrameDto {
    turn_index: usize,
    turn_number: u32,
    player: Player,
    dice: Option<[u8; 2]>,
    board: BoardSnapDto,
    eval: Option<EvalDto>,
    luck: Option<f32>,
    played_move: Option<PlayedMoveReviewDto>,
    top_moves: Vec<TopMoveReviewDto>,
    is_final: bool,
}

#[derive(Serialize)]
struct PlayerSummaryDto {
    moves_analyzed: usize,
    avg_equity_loss: f32,
    accuracy_pct: Option<f32>,
    total_luck: Option<f32>,
    best: usize,
    good: usize,
    inaccuracy: usize,
    blunder: usize,
}

#[derive(Serialize)]
struct SummaryDto {
    white: PlayerSummaryDto,
    black: PlayerSummaryDto,
}

#[derive(Serialize)]
struct ReviewAnalysisDto {
    frames: Vec<ReviewFrameDto>,
    summary: SummaryDto,
    ply: u8,
}

fn format_turn_label(moves: &[CheckerMove]) -> String {
    if moves.is_empty() {
        return "PASS (aucun coup légal)".to_string();
    }
    moves
        .iter()
        .map(|m| {
            let f = m
                .from
                .map_or_else(|| "Bar".to_string(), |p| (p + 1).to_string());
            let t = m
                .to
                .map_or_else(|| "Off".to_string(), |p| (p + 1).to_string());
            let hit = if m.hit { "*" } else { "" };
            format!("{f}→{t}{hit}")
        })
        .collect::<Vec<_>>()
        .join("  ")
}

fn to_move_dtos(moves: &[CheckerMove]) -> Vec<MoveDto> {
    moves
        .iter()
        .map(|m| MoveDto {
            from_point: m.from,
            to_point: m.to,
            die: m.die,
            hit: m.hit,
        })
        .collect()
}

fn grade_loss(loss: f32) -> (&'static str, &'static str) {
    if loss < 0.02 {
        ("best", "Meilleur coup")
    } else if loss < 0.08 {
        ("good", "Bon coup")
    } else if loss < 0.20 {
        ("inaccuracy", "Imprécision")
    } else {
        ("blunder", "Blunder")
    }
}

fn is_closed_out(board: &Board) -> bool {
    match board.turn {
        Player::White => board.bar[0] > 0 && board.points[18..24].iter().all(|&c| c <= -2),
        Player::Black => board.bar[1] > 0 && board.points[0..6].iter().all(|&c| c >= 2),
    }
}

#[wasm_bindgen]
pub struct WasmEngine {
    game: GameState,
    model: Option<MlpNet>,
    mode: String,
    white_agent: String,
    black_agent: String,
    last_turn: Option<LastTurnDto>,
    last_analysis: Option<AnalysisDto>,
    rng_counter: u64,
}

#[wasm_bindgen]
impl WasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            game: GameState::new(42),
            model: None,
            mode: "human_vs_bot".to_string(),
            white_agent: "human".to_string(),
            black_agent: "td_gammon_2ply".to_string(),
            last_turn: None,
            last_analysis: None,
            rng_counter: 1,
        }
    }

    pub fn load_weights(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        let net = MlpNet::from_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
        self.model = Some(net);
        Ok(())
    }

    pub fn new_game(&mut self, mode: &str, white_agent: &str, black_agent: &str, seed: u64) -> String {
        self.game = GameState::new(seed);
        self.mode = mode.to_string();
        self.white_agent = white_agent.to_string();
        self.black_agent = black_agent.to_string();
        self.last_turn = None;
        self.last_analysis = None;
        self.get_state()
    }

    pub fn get_state(&self) -> String {
        let b = self.game.board;
        let turns = self.game.legal_turns();
        let active_agent = match b.turn {
            Player::White => &self.white_agent,
            Player::Black => &self.black_agent,
        };
        let is_bot_turn = active_agent != "human" && !self.game.is_over();
        let eval = self.model.as_ref().map(|m| {
            let (pct, eq) = m.evaluate_board_white(&b);
            EvalDto {
                white_win_pct: pct,
                white_equity: eq,
            }
        });

        let dto = StateDto {
            points: b.points,
            bar: b.bar,
            borne_off: b.borne_off,
            turn: b.turn,
            pip_counts: PipCounts {
                white: b.pip_count(Player::White),
                black: b.pip_count(Player::Black),
            },
            dice: self.game.current_dice,
            legal_turns: turns
                .iter()
                .enumerate()
                .map(|(i, t)| TurnDto {
                    index: i,
                    label: format_turn_label(&t.moves),
                    moves: to_move_dtos(&t.moves),
                })
                .collect(),
            is_over: self.game.is_over(),
            outcome: self.game.outcome().map(|o| OutcomeDto {
                winner: o.winner,
                points: o.points,
            }),
            turn_count: self.game.history.len(),
            mode: self.mode.clone(),
            white_agent: self.white_agent.clone(),
            black_agent: self.black_agent.clone(),
            is_bot_turn,
            last_turn: self.last_turn.as_ref().map(|lt| LastTurnDto {
                player: lt.player,
                dice: lt.dice,
                label: lt.label.clone(),
                moves: lt
                    .moves
                    .iter()
                    .map(|m| MoveDto {
                        from_point: m.from_point,
                        to_point: m.to_point,
                        die: m.die,
                        hit: m.hit,
                    })
                    .collect(),
            }),
            eval,
            last_analysis: self.last_analysis.as_ref().map(|a| AnalysisDto {
                grade: a.grade.clone(),
                label: a.label.clone(),
                equity_loss: a.equity_loss,
                best_move_label: a.best_move_label.clone(),
                played_label: a.played_label.clone(),
            }),
        };

        serde_json::to_string(&dto).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn roll_dice(&mut self) -> String {
        if !self.game.is_over() && self.game.current_dice.is_none() {
            self.game.roll_dice();
        }
        self.get_state()
    }

    pub fn apply_human_turn(&mut self, turn_idx: usize) -> Result<String, JsValue> {
        if self.game.is_over() {
            return Err(JsValue::from_str("Game is already over"));
        }
        let dice = self
            .game
            .current_dice
            .ok_or_else(|| JsValue::from_str("Roll dice first"))?;
        let turns = self.game.legal_turns();
        if turn_idx >= turns.len() {
            return Err(JsValue::from_str("turn_idx out of bounds"));
        }
        let chosen = turns[turn_idx].clone();
        let active_player = self.game.board.turn;
        let analysis = self.analyze_human_choice(&turns, turn_idx);

        self.game
            .apply_turn(turn_idx)
            .map_err(|e| JsValue::from_str(&e))?;

        self.last_analysis = analysis;
        self.last_turn = Some(LastTurnDto {
            player: active_player,
            dice: Some(dice),
            label: format_turn_label(&chosen.moves),
            moves: to_move_dtos(&chosen.moves),
        });
        self.auto_skip_closed_out();
        Ok(self.get_state())
    }

    pub fn apply_bot_step(&mut self) -> Result<String, JsValue> {
        if self.game.is_over() {
            return Err(JsValue::from_str("Game is already over"));
        }
        if self.game.current_dice.is_none() {
            self.game.roll_dice();
        }
        let dice = self.game.current_dice.unwrap();
        let active_player = self.game.board.turn;
        let agent_kind = match active_player {
            Player::White => self.white_agent.clone(),
            Player::Black => self.black_agent.clone(),
        };
        if agent_kind == "human" {
            return Err(JsValue::from_str("Current turn belongs to human"));
        }

        let turns = self.game.legal_turns();
        let idx = match agent_kind.as_str() {
            "random" => {
                self.rng_counter = self.rng_counter.wrapping_mul(6364136223846793005).wrapping_add(1);
                (self.rng_counter as usize) % turns.len().max(1)
            }
            "heuristic" => heuristic_select(active_player, &turns),
            "td_gammon" => match &self.model {
                Some(m) => m.select_1ply(&turns),
                None => heuristic_select(active_player, &turns),
            },
            "td_gammon_2ply" => match &self.model {
                Some(m) => {
                    let ranked = m.evaluate_candidates_2ply(active_player, &turns, None, 8);
                    ranked.first().map(|&(i, _)| i).unwrap_or(0)
                }
                None => heuristic_select(active_player, &turns),
            },
            _ => heuristic_select(active_player, &turns),
        };

        let chosen = turns[idx].clone();
        self.game
            .apply_turn(idx)
            .map_err(|e| JsValue::from_str(&e))?;

        self.last_turn = Some(LastTurnDto {
            player: active_player,
            dice: Some(dice),
            label: format_turn_label(&chosen.moves),
            moves: to_move_dtos(&chosen.moves),
        });
        self.auto_skip_closed_out();
        Ok(self.get_state())
    }

    pub fn export_game_json(&self) -> Result<String, JsValue> {
        self.game
            .export_game_json()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn analyze_game_json(&self, game_json: &str) -> Result<String, JsValue> {
        let record: GameRecord =
            serde_json::from_str(game_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut board = record.initial_board;
        let mut frames = Vec::with_capacity(record.turns.len() + 1);

        struct Acc {
            losses: Vec<f32>,
            luck: f32,
            best: usize,
            good: usize,
            inaccuracy: usize,
            blunder: usize,
        }
        let mut acc_w = Acc {
            losses: Vec::new(),
            luck: 0.0,
            best: 0,
            good: 0,
            inaccuracy: 0,
            blunder: 0,
        };
        let mut acc_b = Acc {
            losses: Vec::new(),
            luck: 0.0,
            best: 0,
            good: 0,
            inaccuracy: 0,
            blunder: 0,
        };

        for (turn_idx, rec) in record.turns.iter().enumerate() {
            let active_player = board.turn;
            let legal_turns = generate_legal_turns(&board, rec.dice);
            let played_idx = match_played_turn(&legal_turns, &rec.moves)
                .map_err(|e| JsValue::from_str(&e))?;
            let played_turn = &legal_turns[played_idx];

            let board_eval = self.model.as_ref().map(|m| {
                let (pct, eq) = m.evaluate_board_white(&board);
                EvalDto {
                    white_win_pct: pct,
                    white_equity: eq,
                }
            });

            let mut roll_luck: Option<f32> = None;
            let mut played_info = PlayedMoveReviewDto {
                label: format_turn_label(&played_turn.moves),
                moves: to_move_dtos(&played_turn.moves),
                equity: None,
                equity_loss: None,
                grade: None,
                grade_label: None,
                rank: None,
            };
            let mut top_moves = Vec::new();

            if let Some(m) = &self.model {
                let luck_val = (m.compute_roll_luck(&board, rec.dice) * 1000.0).round() / 1000.0;
                roll_luck = Some(luck_val);
                let acc = match active_player {
                    Player::White => &mut acc_w,
                    Player::Black => &mut acc_b,
                };
                acc.luck += luck_val;

                if legal_turns.len() == 1 {
                    let after = &played_turn.afterstate;
                    let eq = if after.borne_off[0] == 15 || after.borne_off[1] == 15 {
                        terminal_win_points(after, active_player) as f32
                    } else {
                        -MlpNet::expected_equity(&m.predict_probs(&encode_tesauro(after)))
                    };
                    let eq_r = (eq * 1000.0).round() / 1000.0;
                    played_info.equity = Some(eq_r);
                    played_info.equity_loss = Some(0.0);
                    played_info.grade = Some("best".to_string());
                    played_info.grade_label = Some("Coup forcé".to_string());
                    played_info.rank = Some(1);
                    top_moves.push(TopMoveReviewDto {
                        rank: 1,
                        label: played_info.label.clone(),
                        moves: to_move_dtos(&played_turn.moves),
                        equity: eq_r,
                        equity_loss: 0.0,
                        is_played: true,
                    });
                } else if legal_turns.len() > 1 {
                    let ranked =
                        m.evaluate_candidates_2ply(active_player, &legal_turns, Some(played_idx), 8);
                    let best_eq = ranked[0].1;
                    let played_eq = ranked
                        .iter()
                        .find(|&&(i, _)| i == played_idx)
                        .map(|&(_, e)| e)
                        .unwrap_or(best_eq);
                    let loss = (best_eq - played_eq).max(0.0);
                    let (grade, grade_label) = grade_loss(loss);
                    let played_rank = ranked
                        .iter()
                        .position(|&(i, _)| i == played_idx)
                        .map(|p| p + 1)
                        .unwrap_or(1);

                    played_info.equity = Some((played_eq * 1000.0).round() / 1000.0);
                    played_info.equity_loss = Some((loss * 1000.0).round() / 1000.0);
                    played_info.grade = Some(grade.to_string());
                    played_info.grade_label = Some(grade_label.to_string());
                    played_info.rank = Some(played_rank);

                    acc.losses.push(loss);
                    match grade {
                        "best" => acc.best += 1,
                        "good" => acc.good += 1,
                        "inaccuracy" => acc.inaccuracy += 1,
                        _ => acc.blunder += 1,
                    }

                    for (r, &(c_idx, eq)) in ranked.iter().take(5).enumerate() {
                        let t_obj = &legal_turns[c_idx];
                        top_moves.push(TopMoveReviewDto {
                            rank: r + 1,
                            label: format_turn_label(&t_obj.moves),
                            moves: to_move_dtos(&t_obj.moves),
                            equity: (eq * 1000.0).round() / 1000.0,
                            equity_loss: ((best_eq - eq).max(0.0) * 1000.0).round() / 1000.0,
                            is_played: c_idx == played_idx,
                        });
                    }
                    if played_rank > 5 {
                        top_moves.push(TopMoveReviewDto {
                            rank: played_rank,
                            label: played_info.label.clone(),
                            moves: to_move_dtos(&played_turn.moves),
                            equity: (played_eq * 1000.0).round() / 1000.0,
                            equity_loss: (loss * 1000.0).round() / 1000.0,
                            is_played: true,
                        });
                    }
                }
            }

            frames.push(ReviewFrameDto {
                turn_index: turn_idx,
                turn_number: rec.turn_number,
                player: active_player,
                dice: Some(rec.dice),
                board: BoardSnapDto {
                    points: board.points,
                    bar: board.bar,
                    borne_off: board.borne_off,
                    turn: board.turn,
                    pip_counts: PipCounts {
                        white: board.pip_count(Player::White),
                        black: board.pip_count(Player::Black),
                    },
                },
                eval: board_eval,
                luck: roll_luck,
                played_move: Some(played_info),
                top_moves,
                is_final: false,
            });
            board = played_turn.afterstate;
        }

        let final_eval = if board.borne_off[0] == 15 {
            Some(EvalDto {
                white_win_pct: 100.0,
                white_equity: terminal_win_points(&board, Player::White) as f32,
            })
        } else if board.borne_off[1] == 15 {
            Some(EvalDto {
                white_win_pct: 0.0,
                white_equity: -(terminal_win_points(&board, Player::Black) as f32),
            })
        } else {
            self.model.as_ref().map(|m| {
                let (pct, eq) = m.evaluate_board_white(&board);
                EvalDto {
                    white_win_pct: pct,
                    white_equity: eq,
                }
            })
        };

        frames.push(ReviewFrameDto {
            turn_index: frames.len(),
            turn_number: (frames.len() as u32) + 1,
            player: board.turn,
            dice: None,
            board: BoardSnapDto {
                points: board.points,
                bar: board.bar,
                borne_off: board.borne_off,
                turn: board.turn,
                pip_counts: PipCounts {
                    white: board.pip_count(Player::White),
                    black: board.pip_count(Player::Black),
                },
            },
            eval: final_eval,
            luck: None,
            played_move: None,
            top_moves: Vec::new(),
            is_final: true,
        });

        let build_summary = |a: Acc| -> PlayerSummaryDto {
            let n = a.losses.len();
            let avg = if n > 0 {
                a.losses.iter().sum::<f32>() / (n as f32)
            } else {
                0.0
            };
            let accuracy = if self.model.is_some() && n > 0 {
                Some((100.0 * (-3.5 * avg).exp() * 10.0).round() / 10.0)
            } else {
                None
            };
            PlayerSummaryDto {
                moves_analyzed: n,
                avg_equity_loss: (avg * 1000.0).round() / 1000.0,
                accuracy_pct: accuracy,
                total_luck: self.model.as_ref().map(|_| (a.luck * 1000.0).round() / 1000.0),
                best: a.best,
                good: a.good,
                inaccuracy: a.inaccuracy,
                blunder: a.blunder,
            }
        };

        let out = ReviewAnalysisDto {
            frames,
            summary: SummaryDto {
                white: build_summary(acc_w),
                black: build_summary(acc_b),
            },
            ply: if self.model.is_some() { 2 } else { 0 },
        };

        serde_json::to_string(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

impl WasmEngine {
    fn analyze_human_choice(&self, turns: &[TurnMove], chosen_idx: usize) -> Option<AnalysisDto> {
        if turns.len() <= 1 {
            return None;
        }
        let m = self.model.as_ref()?;
        let mut equities = Vec::with_capacity(turns.len());
        let mut best_idx = 0;
        let mut best_eq = f32::NEG_INFINITY;
        for (i, t) in turns.iter().enumerate() {
            let eq = -MlpNet::expected_equity(&m.predict_probs(&encode_tesauro(&t.afterstate)));
            equities.push(eq);
            if eq > best_eq {
                best_eq = eq;
                best_idx = i;
            }
        }
        let loss = (best_eq - equities[chosen_idx]).max(0.0);
        let (grade, label) = grade_loss(loss);
        Some(AnalysisDto {
            grade: grade.to_string(),
            label: label.to_string(),
            equity_loss: (loss * 1000.0).round() / 1000.0,
            best_move_label: format_turn_label(&turns[best_idx].moves),
            played_label: format_turn_label(&turns[chosen_idx].moves),
        })
    }

    fn auto_skip_closed_out(&mut self) {
        if self.game.is_over() {
            return;
        }
        let b = self.game.board;
        if !is_closed_out(&b) {
            return;
        }
        let opp_closed = match b.turn {
            Player::White => b.bar[1] > 0 && b.points[0..6].iter().all(|&c| c >= 2),
            Player::Black => b.bar[0] > 0 && b.points[18..24].iter().all(|&c| c <= -2),
        };
        if opp_closed {
            return;
        }
        let skipped_player = b.turn;
        let _ = self.game.set_dice([1, 1]);
        let _ = self.game.apply_turn(0);
        self.last_turn = Some(LastTurnDto {
            player: skipped_player,
            dice: None,
            label: "PASS auto (plateau fermé)".to_string(),
            moves: Vec::new(),
        });
    }
}

fn match_played_turn(legal_turns: &[TurnMove], recorded: &[CheckerMove]) -> Result<usize, String> {
    if let Some(idx) = legal_turns.iter().position(|lt| lt.moves == recorded) {
        return Ok(idx);
    }
    let count_pairs = |moves: &[CheckerMove]| -> HashMap<(Option<u8>, Option<u8>), usize> {
        let mut map = HashMap::new();
        for m in moves {
            *map.entry((m.from, m.to)).or_insert(0) += 1;
        }
        map
    };
    let rec_map = count_pairs(recorded);
    if let Some(idx) = legal_turns.iter().position(|lt| count_pairs(&lt.moves) == rec_map) {
        return Ok(idx);
    }
    Err("Could not match recorded turn moves".to_string())
}
