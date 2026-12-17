use crate::board::{Board, Player};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CheckerMove {
    /// `None` means entering from the bar; otherwise 0..=23.
    pub from: Option<u8>,
    /// `None` means bearing off; otherwise 0..=23.
    pub to: Option<u8>,
    pub die: u8,
    pub hit: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TurnMove {
    pub moves: Vec<CheckerMove>,
    pub afterstate: Board,
}

pub fn generate_legal_turns(board: &Board, dice: [u8; 2]) -> Vec<TurnMove> {
    if board.borne_off[0] == 15 || board.borne_off[1] == 15 {
        return Vec::new();
    }

    let is_double = dice[0] == dice[1];
    let mut raw_sequences: Vec<(Vec<CheckerMove>, Board)> = Vec::new();

    if is_double {
        let dice_seq = [dice[0]; 4];
        let mut current_moves = Vec::with_capacity(4);
        dfs_moves(board, &dice_seq, 0, &mut current_moves, &mut raw_sequences);
    } else {
        let seq1 = [dice[0], dice[1]];
        let seq2 = [dice[1], dice[0]];
        let mut current_moves = Vec::with_capacity(2);
        dfs_moves(board, &seq1, 0, &mut current_moves, &mut raw_sequences);
        dfs_moves(board, &seq2, 0, &mut current_moves, &mut raw_sequences);
    }

    let max_len = raw_sequences.iter().map(|(m, _)| m.len()).max().unwrap_or(0);

    if max_len == 0 {
        let mut after = *board;
        after.turn = board.turn.opponent();
        return vec![TurnMove {
            moves: Vec::new(),
            afterstate: after,
        }];
    }

    let mut filtered: Vec<(Vec<CheckerMove>, Board)> = raw_sequences
        .into_iter()
        .filter(|(m, _)| m.len() == max_len)
        .collect();

    // If non-double and only 1 die can be played, must play the higher die if possible.
    if !is_double && max_len == 1 {
        let high = dice[0].max(dice[1]);
        let has_high = filtered.iter().any(|(m, _)| m[0].die == high);
        if has_high {
            filtered.retain(|(m, _)| m[0].die == high);
        }
    }

    // Deduplicate by resulting afterstate (with turn flipped to opponent).
    let mut seen: HashSet<Board> = HashSet::with_capacity(filtered.len());
    let mut results = Vec::with_capacity(filtered.len());
    let next_turn = board.turn.opponent();

    for (moves, mut afterstate) in filtered {
        afterstate.turn = next_turn;
        if seen.insert(afterstate) {
            results.push(TurnMove { moves, afterstate });
        }
    }

    results
}

fn dfs_moves(
    board: &Board,
    dice_seq: &[u8],
    depth: usize,
    current_moves: &mut Vec<CheckerMove>,
    out: &mut Vec<(Vec<CheckerMove>, Board)>,
) {
    if depth >= dice_seq.len() {
        out.push((current_moves.clone(), *board));
        return;
    }

    let die = dice_seq[depth];
    let step_moves = generate_single_die_moves(board, die);

    if step_moves.is_empty() {
        if !current_moves.is_empty() {
            out.push((current_moves.clone(), *board));
        }
        return;
    }

    for (cm, next_board) in step_moves {
        current_moves.push(cm);
        dfs_moves(&next_board, dice_seq, depth + 1, current_moves, out);
        current_moves.pop();
    }
}

fn generate_single_die_moves(board: &Board, die: u8) -> Vec<(CheckerMove, Board)> {
    let player = board.turn;
    let p_idx = player.idx();
    let opp = player.opponent();
    let opp_idx = opp.idx();
    let sign = player.sign();
    let mut moves = Vec::new();

    // 1. Must enter from bar if any checker is on the bar.
    if board.bar[p_idx] > 0 {
        let dest = match player {
            Player::White => (24 - die) as usize,
            Player::Black => (die - 1) as usize,
        };
        if let Some((next_board, hit)) = try_place_on_point(board, player, dest) {
            let mut nb = next_board;
            nb.bar[p_idx] -= 1;
            if hit {
                nb.bar[opp_idx] += 1;
            }
            moves.push((
                CheckerMove {
                    from: None,
                    to: Some(dest as u8),
                    die,
                    hit,
                },
                nb,
            ));
        }
        return moves;
    }

    // 2. Normal moves & bearing off.
    let can_bear_off = board.can_bear_off(player);

    for from in 0..24usize {
        if board.points[from] * sign <= 0 {
            continue;
        }

        match player {
            Player::White => {
                let d = die as usize;
                if from >= d {
                    let dest = from - d;
                    if let Some((mut nb, hit)) = try_place_on_point(board, player, dest) {
                        nb.points[from] -= 1;
                        if hit {
                            nb.bar[opp_idx] += 1;
                        }
                        moves.push((
                            CheckerMove {
                                from: Some(from as u8),
                                to: Some(dest as u8),
                                die,
                                hit,
                            },
                            nb,
                        ));
                    }
                } else if can_bear_off {
                    let exact = from + 1 == d;
                    let over_roll = d > from + 1 && !has_higher_white(board, from);
                    if exact || over_roll {
                        let mut nb = *board;
                        nb.points[from] -= 1;
                        nb.borne_off[0] += 1;
                        moves.push((
                            CheckerMove {
                                from: Some(from as u8),
                                to: None,
                                die,
                                hit: false,
                            },
                            nb,
                        ));
                    }
                }
            }
            Player::Black => {
                let d = die as usize;
                let dest = from + d;
                if dest < 24 {
                    if let Some((mut nb, hit)) = try_place_on_point(board, player, dest) {
                        nb.points[from] += 1;
                        if hit {
                            nb.bar[opp_idx] += 1;
                        }
                        moves.push((
                            CheckerMove {
                                from: Some(from as u8),
                                to: Some(dest as u8),
                                die,
                                hit,
                            },
                            nb,
                        ));
                    }
                } else if can_bear_off {
                    let needed = 24 - from;
                    let exact = needed == d;
                    let over_roll = d > needed && !has_higher_black(board, from);
                    if exact || over_roll {
                        let mut nb = *board;
                        nb.points[from] += 1;
                        nb.borne_off[1] += 1;
                        moves.push((
                            CheckerMove {
                                from: Some(from as u8),
                                to: None,
                                die,
                                hit: false,
                            },
                            nb,
                        ));
                    }
                }
            }
        }
    }

    moves
}

#[inline]
fn try_place_on_point(board: &Board, player: Player, dest: usize) -> Option<(Board, bool)> {
    let dest_val = board.points[dest];
    let sign = player.sign();
    // Blocked if opponent has >= 2 checkers on dest.
    if dest_val * sign <= -2 {
        return None;
    }
    let mut nb = *board;
    let hit = dest_val * sign == -1;
    if hit {
        nb.points[dest] = sign;
    } else {
        nb.points[dest] += sign;
    }
    Some((nb, hit))
}

#[inline]
fn has_higher_white(board: &Board, from: usize) -> bool {
    board.points[(from + 1)..6].iter().any(|&c| c > 0)
}

#[inline]
fn has_higher_black(board: &Board, from: usize) -> bool {
    board.points[18..from].iter().any(|&c| c < 0)
}
