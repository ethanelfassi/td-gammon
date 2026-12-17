use crate::board::{Board, Player};
use crate::moves::{generate_legal_turns, CheckerMove, TurnMove};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    pub winner: Player,
    /// 1 = Normal, 2 = Gammon, 3 = Backgammon
    pub points: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnRecord {
    pub turn_number: u32,
    pub player: Player,
    pub dice: [u8; 2],
    pub moves: Vec<CheckerMove>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PositionSnapshot {
    pub board: Board,
    pub dice: Option<[u8; 2]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameRecord {
    pub initial_board: Board,
    pub turns: Vec<TurnRecord>,
    pub outcome: Option<Outcome>,
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub board: Board,
    pub initial_board: Board,
    pub current_dice: Option<[u8; 2]>,
    pub history: Vec<TurnRecord>,
    pub seed: u64,
    rng: SmallRng,
}

impl GameState {
    pub fn new(seed: u64) -> Self {
        let board = Board::initial();
        Self {
            board,
            initial_board: board,
            current_dice: None,
            history: Vec::new(),
            seed,
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    pub fn from_position(snapshot: PositionSnapshot, seed: u64) -> Result<Self, String> {
        if !snapshot.board.is_valid() {
            return Err("Invalid board: each player must have exactly 15 checkers".to_string());
        }
        if let Some([d1, d2]) = snapshot.dice {
            if !(1..=6).contains(&d1) || !(1..=6).contains(&d2) {
                return Err("Invalid dice values: must be between 1 and 6".to_string());
            }
        }
        Ok(Self {
            board: snapshot.board,
            initial_board: snapshot.board,
            current_dice: snapshot.dice,
            history: Vec::new(),
            seed,
            rng: SmallRng::seed_from_u64(seed),
        })
    }

    pub fn roll_dice(&mut self) -> [u8; 2] {
        let d1 = self.rng.gen_range(1..=6);
        let d2 = self.rng.gen_range(1..=6);
        let dice = [d1, d2];
        self.current_dice = Some(dice);
        dice
    }

    pub fn set_dice(&mut self, dice: [u8; 2]) -> Result<(), String> {
        if !(1..=6).contains(&dice[0]) || !(1..=6).contains(&dice[1]) {
            return Err("Dice must be in 1..=6".to_string());
        }
        self.current_dice = Some(dice);
        Ok(())
    }

    pub fn legal_turns(&self) -> Vec<TurnMove> {
        if self.is_over() {
            return Vec::new();
        }
        match self.current_dice {
            Some(dice) => generate_legal_turns(&self.board, dice),
            None => Vec::new(),
        }
    }

    pub fn apply_turn(&mut self, turn_idx: usize) -> Result<(), String> {
        if self.is_over() {
            return Err("Game is already over".to_string());
        }
        let dice = self
            .current_dice
            .ok_or_else(|| "Dice must be rolled before applying a turn".to_string())?;
        let turns = generate_legal_turns(&self.board, dice);
        let chosen = turns
            .into_iter()
            .nth(turn_idx)
            .ok_or_else(|| format!("Turn index {turn_idx} out of bounds"))?;

        let turn_number = (self.history.len() as u32) + 1;
        self.history.push(TurnRecord {
            turn_number,
            player: self.board.turn,
            dice,
            moves: chosen.moves,
        });
        self.board = chosen.afterstate;
        self.current_dice = None;
        Ok(())
    }

    pub fn is_over(&self) -> bool {
        self.board.borne_off[0] == 15 || self.board.borne_off[1] == 15
    }

    pub fn outcome(&self) -> Option<Outcome> {
        if self.board.borne_off[0] == 15 {
            Some(Outcome {
                winner: Player::White,
                points: self.loser_points(Player::White, Player::Black),
            })
        } else if self.board.borne_off[1] == 15 {
            Some(Outcome {
                winner: Player::Black,
                points: self.loser_points(Player::Black, Player::White),
            })
        } else {
            None
        }
    }

    fn loser_points(&self, winner: Player, loser: Player) -> u8 {
        if self.board.borne_off[loser.idx()] > 0 {
            return 1;
        }
        // Gammon or Backgammon: loser has 0 checkers borne off.
        // Backgammon if loser has a checker on the bar or in winner's home board.
        let on_bar = self.board.bar[loser.idx()] > 0;
        let in_winner_home = match winner {
            Player::White => self.board.points[0..6].iter().any(|&c| c < 0),
            Player::Black => self.board.points[18..24].iter().any(|&c| c > 0),
        };
        if on_bar || in_winner_home {
            3
        } else {
            2
        }
    }

    pub fn export_position_json(&self) -> Result<String, String> {
        let snap = PositionSnapshot {
            board: self.board,
            dice: self.current_dice,
        };
        serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())
    }

    pub fn import_position_json(json_str: &str, seed: u64) -> Result<Self, String> {
        let snap: PositionSnapshot =
            serde_json::from_str(json_str).map_err(|e| format!("Invalid JSON: {e}"))?;
        Self::from_position(snap, seed)
    }

    pub fn export_game_json(&self) -> Result<String, String> {
        let record = GameRecord {
            initial_board: self.initial_board,
            turns: self.history.clone(),
            outcome: self.outcome(),
        };
        serde_json::to_string_pretty(&record).map_err(|e| e.to_string())
    }

    pub fn import_game_json(json_str: &str, seed: u64) -> Result<Self, String> {
        let record: GameRecord =
            serde_json::from_str(json_str).map_err(|e| format!("Invalid JSON: {e}"))?;
        if !record.initial_board.is_valid() {
            return Err("Invalid initial_board in GameRecord".to_string());
        }
        let mut state = Self {
            board: record.initial_board,
            initial_board: record.initial_board,
            current_dice: None,
            history: Vec::with_capacity(record.turns.len()),
            seed,
            rng: SmallRng::seed_from_u64(seed),
        };
        for turn in record.turns {
            if state.board.turn != turn.player {
                return Err(format!(
                    "Turn {} player mismatch: expected {:?}, got {:?}",
                    turn.turn_number, state.board.turn, turn.player
                ));
            }
            state.set_dice(turn.dice)?;
            let legal = state.legal_turns();
            let idx = legal
                .iter()
                .position(|lt| lt.moves == turn.moves)
                .or_else(|| {
                    // Fallback: match by resulting afterstate in case move ordering differed
                    let mut sim = state.board;
                    for cm in &turn.moves {
                        apply_single_unchecked(&mut sim, *cm);
                    }
                    sim.turn = sim.turn.opponent();
                    legal.iter().position(|lt| lt.afterstate == sim)
                })
                .ok_or_else(|| format!("Illegal move sequence in turn {}", turn.turn_number))?;
            state.apply_turn(idx)?;
        }
        Ok(state)
    }
}

fn apply_single_unchecked(board: &mut Board, cm: CheckerMove) {
    let player = board.turn;
    let p_idx = player.idx();
    let opp_idx = player.opponent().idx();
    let sign = player.sign();

    match cm.from {
        None => board.bar[p_idx] -= 1,
        Some(f) => board.points[f as usize] -= sign,
    }
    match cm.to {
        None => board.borne_off[p_idx] += 1,
        Some(t) => {
            let t_idx = t as usize;
            if cm.hit {
                board.points[t_idx] = sign;
                board.bar[opp_idx] += 1;
            } else {
                board.points[t_idx] += sign;
            }
        }
    }
}
