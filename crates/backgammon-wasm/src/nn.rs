use backgammon_core::{
    encode_tesauro, generate_legal_turns, Board, Player, TurnMove, FEATURE_DIM,
};

pub const ALL_DICE: [(u8, u8, f32); 21] = [
    (1, 1, 1.0 / 36.0),
    (1, 2, 2.0 / 36.0),
    (1, 3, 2.0 / 36.0),
    (1, 4, 2.0 / 36.0),
    (1, 5, 2.0 / 36.0),
    (1, 6, 2.0 / 36.0),
    (2, 2, 1.0 / 36.0),
    (2, 3, 2.0 / 36.0),
    (2, 4, 2.0 / 36.0),
    (2, 5, 2.0 / 36.0),
    (2, 6, 2.0 / 36.0),
    (3, 3, 1.0 / 36.0),
    (3, 4, 2.0 / 36.0),
    (3, 5, 2.0 / 36.0),
    (3, 6, 2.0 / 36.0),
    (4, 4, 1.0 / 36.0),
    (4, 5, 2.0 / 36.0),
    (4, 6, 2.0 / 36.0),
    (5, 5, 1.0 / 36.0),
    (5, 6, 2.0 / 36.0),
    (6, 6, 1.0 / 36.0),
];

const EQUITY_WEIGHTS: [f32; 6] = [1.0, 2.0, 3.0, -1.0, -2.0, -3.0];

pub struct MlpNet {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
}

impl MlpNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("Weight file too short".to_string());
        }
        let input_dim = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let hidden_dim = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let output_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;

        if input_dim != FEATURE_DIM || output_dim != 6 {
            return Err(format!(
                "Unsupported model dims: input={input_dim}, output={output_dim}"
            ));
        }

        let n_w1 = hidden_dim * input_dim;
        let n_b1 = hidden_dim;
        let n_w2 = hidden_dim * hidden_dim;
        let n_b2 = hidden_dim;
        let n_w3 = output_dim * hidden_dim;
        let n_b3 = output_dim;
        let total_floats = n_w1 + n_b1 + n_w2 + n_b2 + n_w3 + n_b3;
        let expected_bytes = 12 + total_floats * 4;

        if bytes.len() != expected_bytes {
            return Err(format!(
                "Weight size mismatch: expected {expected_bytes} bytes, got {}",
                bytes.len()
            ));
        }

        let mut offset = 12;
        let mut read_floats = |count: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let v = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                out.push(v);
                offset += 4;
            }
            out
        };

        Ok(Self {
            input_dim,
            hidden_dim,
            output_dim,
            w1: read_floats(n_w1),
            b1: read_floats(n_b1),
            w2: read_floats(n_w2),
            b2: read_floats(n_b2),
            w3: read_floats(n_w3),
            b3: read_floats(n_b3),
        })
    }

    pub fn predict_probs(&self, features: &[f32; FEATURE_DIM]) -> [f32; 6] {
        let h = self.hidden_dim;
        let mut h1 = vec![0.0f32; h];
        for r in 0..h {
            let row = &self.w1[r * self.input_dim..(r + 1) * self.input_dim];
            let mut acc = self.b1[r];
            for c in 0..self.input_dim {
                acc += row[c] * features[c];
            }
            h1[r] = if acc > 0.0 { acc } else { 0.0 };
        }

        let mut h2 = vec![0.0f32; h];
        for r in 0..h {
            let row = &self.w2[r * h..(r + 1) * h];
            let mut acc = self.b2[r];
            for c in 0..h {
                acc += row[c] * h1[c];
            }
            h2[r] = if acc > 0.0 { acc } else { 0.0 };
        }

        let mut logits = [0.0f32; 6];
        let mut max_logit = f32::NEG_INFINITY;
        for r in 0..6 {
            let row = &self.w3[r * h..(r + 1) * h];
            let mut acc = self.b3[r];
            for c in 0..h {
                acc += row[c] * h2[c];
            }
            logits[r] = acc;
            if acc > max_logit {
                max_logit = acc;
            }
        }

        let mut probs = [0.0f32; 6];
        let mut sum = 0.0f32;
        for i in 0..6 {
            let e = (logits[i] - max_logit).exp();
            probs[i] = e;
            sum += e;
        }
        for p in &mut probs {
            *p /= sum;
        }
        probs
    }

    #[inline]
    pub fn expected_equity(probs: &[f32; 6]) -> f32 {
        let mut eq = 0.0f32;
        for i in 0..6 {
            eq += probs[i] * EQUITY_WEIGHTS[i];
        }
        eq
    }

    #[inline]
    pub fn flip_probs(probs: &[f32; 6]) -> [f32; 6] {
        [probs[3], probs[4], probs[5], probs[0], probs[1], probs[2]]
    }

    pub fn evaluate_board_white(&self, board: &Board) -> (f32, f32) {
        let feat = encode_tesauro(board);
        let mut probs = self.predict_probs(&feat);
        if board.turn == Player::Black {
            probs = Self::flip_probs(&probs);
        }
        let win_pct = (probs[0] + probs[1] + probs[2]) * 100.0;
        let eq = Self::expected_equity(&probs);
        ((win_pct * 10.0).round() / 10.0, (eq * 1000.0).round() / 1000.0)
    }

    pub fn select_1ply(&self, turns: &[TurnMove]) -> usize {
        if turns.len() <= 1 {
            return 0;
        }
        let mut best_idx = 0;
        let mut min_opp_eq = f32::INFINITY;
        for (idx, t) in turns.iter().enumerate() {
            let feat = encode_tesauro(&t.afterstate);
            let eq = Self::expected_equity(&self.predict_probs(&feat));
            if eq < min_opp_eq {
                min_opp_eq = eq;
                best_idx = idx;
            }
        }
        best_idx
    }

    pub fn evaluate_candidates_2ply(
        &self,
        active_player: Player,
        turns: &[TurnMove],
        must_include: Option<usize>,
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        if turns.is_empty() {
            return Vec::new();
        }
        let mut one_ply: Vec<(usize, f32)> = turns
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let feat = encode_tesauro(&t.afterstate);
                (i, Self::expected_equity(&self.predict_probs(&feat)))
            })
            .collect();
        one_ply.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let k = top_k.min(one_ply.len());
        let mut candidates: Vec<usize> = one_ply[..k].iter().map(|&(i, _)| i).collect();
        if let Some(m_idx) = must_include {
            if !candidates.contains(&m_idx) {
                candidates.push(m_idx);
            }
        }

        let mut results = Vec::with_capacity(candidates.len());
        for cand_idx in candidates {
            let after = &turns[cand_idx].afterstate;
            if after.borne_off[0] == 15 || after.borne_off[1] == 15 {
                let pts = terminal_win_points(after, active_player) as f32;
                results.push((cand_idx, pts));
                continue;
            }

            let mut expected_val = 0.0f32;
            for &(d1, d2, prob) in &ALL_DICE {
                let replies = generate_legal_turns(after, [d1, d2]);
                let mut worst_for_me = f32::INFINITY;
                for r in &replies {
                    let feat = encode_tesauro(&r.afterstate);
                    let eq = Self::expected_equity(&self.predict_probs(&feat));
                    if eq < worst_for_me {
                        worst_for_me = eq;
                    }
                }
                expected_val += prob * worst_for_me;
            }
            results.push((cand_idx, expected_val));
        }

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results
    }

    pub fn compute_roll_luck(&self, board: &Board, dice: [u8; 2]) -> f32 {
        let actual_pair = (dice[0].min(dice[1]), dice[0].max(dice[1]));
        let active = board.turn;
        let mut avg_eq = 0.0f32;
        let mut actual_eq = 0.0f32;

        for &(a, b, prob) in &ALL_DICE {
            let turns = generate_legal_turns(board, [a, b]);
            let mut best_roll_eq = f32::NEG_INFINITY;
            for t in &turns {
                let after = &t.afterstate;
                let eq = if after.borne_off[0] == 15 || after.borne_off[1] == 15 {
                    terminal_win_points(after, active) as f32
                } else {
                    let feat = encode_tesauro(after);
                    -Self::expected_equity(&self.predict_probs(&feat))
                };
                if eq > best_roll_eq {
                    best_roll_eq = eq;
                }
            }
            if best_roll_eq == f32::NEG_INFINITY {
                best_roll_eq = 0.0;
            }
            avg_eq += prob * best_roll_eq;
            if (a, b) == actual_pair {
                actual_eq = best_roll_eq;
            }
        }
        actual_eq - avg_eq
    }
}

pub fn terminal_win_points(after: &Board, winner: Player) -> u8 {
    let loser = winner.opponent();
    if after.borne_off[loser.idx()] > 0 {
        return 1;
    }
    if after.bar[loser.idx()] > 0 {
        return 3;
    }
    let in_winner_home = match winner {
        Player::White => after.points[0..6].iter().any(|&c| c < 0),
        Player::Black => after.points[18..24].iter().any(|&c| c > 0),
    };
    if in_winner_home {
        3
    } else {
        2
    }
}

pub fn heuristic_select(active_player: Player, turns: &[TurnMove]) -> usize {
    if turns.len() <= 1 {
        return 0;
    }
    let mut best_idx = 0;
    let mut best_score = f32::NEG_INFINITY;
    for (idx, t) in turns.iter().enumerate() {
        let s = heuristic_eval(&t.afterstate, active_player);
        if s > best_score {
            best_score = s;
            best_idx = idx;
        }
    }
    best_idx
}

fn heuristic_eval(board: &Board, player: Player) -> f32 {
    let mut my_pts = [0i8; 24];
    let (my_bar, opp_bar, my_off, my_pips, opp_pips) = match player {
        Player::White => {
            my_pts = board.points;
            (
                board.bar[0],
                board.bar[1],
                board.borne_off[0],
                board.pip_count(Player::White),
                board.pip_count(Player::Black),
            )
        }
        Player::Black => {
            for i in 0..24 {
                my_pts[i] = -board.points[23 - i];
            }
            (
                board.bar[1],
                board.bar[0],
                board.borne_off[1],
                board.pip_count(Player::Black),
                board.pip_count(Player::White),
            )
        }
    };

    if my_off == 15 {
        return 10_000.0;
    }

    let mut score = (opp_pips as f32 - my_pips as f32) * 0.45;
    score -= (my_bar as f32) * 18.0;
    score += (opp_bar as f32) * 16.0;
    score += (my_off as f32) * 10.0;

    let mut furthest_opp: i32 = -1;
    for (i, &c) in my_pts.iter().enumerate() {
        if c < 0 {
            furthest_opp = i as i32;
            break;
        }
    }
    if opp_bar > 0 {
        furthest_opp = -1;
    }

    let mut consecutive = 0;
    let mut max_prime = 0;
    for i in 0..24 {
        let val = my_pts[i];
        if val >= 2 {
            consecutive += 1;
            if consecutive > max_prime {
                max_prime = consecutive;
            }
            if i <= 5 {
                score += 4.5;
            } else if i <= 11 {
                score += 2.5;
            } else if i >= 18 {
                score += 3.2;
            } else {
                score += 1.5;
            }
            if val > 4 && i > 5 {
                score -= ((val - 4) as f32) * 0.6;
            }
        } else {
            consecutive = 0;
        }

        if val == 1 {
            let in_danger = opp_bar > 0 || (furthest_opp != -1 && furthest_opp < i as i32);
            if in_danger {
                score -= 4.0 + ((23 - i) as f32) * 0.25;
            } else {
                score -= 0.5;
            }
        }
    }
    if max_prime >= 3 {
        score += ((max_prime - 2) as f32) * 3.5;
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_net(hidden: usize) -> MlpNet {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(FEATURE_DIM as u32).to_le_bytes());
        bytes.extend_from_slice(&(hidden as u32).to_le_bytes());
        bytes.extend_from_slice(&6u32.to_le_bytes());
        let total = hidden * FEATURE_DIM + hidden + hidden * hidden + hidden + 6 * hidden + 6;
        for i in 0..total {
            let val = ((i % 7) as f32 - 3.0) * 0.01;
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        MlpNet::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn mlp_probs_sum_to_one_and_2ply_runs() {
        let net = dummy_net(16);
        let b = Board::initial();
        let feat = encode_tesauro(&b);
        let probs = net.predict_probs(&feat);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        let turns = generate_legal_turns(&b, [3, 1]);
        let ranked = net.evaluate_candidates_2ply(b.turn, &turns, Some(0), 4);
        assert!(!ranked.is_empty());
        let luck = net.compute_roll_luck(&b, [6, 6]);
        assert!(luck.is_finite());
    }
}
