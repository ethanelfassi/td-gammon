use crate::board::{Board, Player};

pub const FEATURE_DIM: usize = 198;

/// Standard 198-float Tesauro-style feature vector from the active player's canonical view:
/// - 24 * 4 = 96 floats for active player's points
/// - 24 * 4 = 96 floats for opponent's points
/// - 2 floats for bar (active, opponent) scaled by 1/2
/// - 2 floats for borne_off (active, opponent) scaled by 1/15
/// - 2 floats for turn indicator ([1, 0] White, [0, 1] Black)
pub fn encode_tesauro(board: &Board) -> [f32; FEATURE_DIM] {
    let canon = board.to_canonical();
    let mut feat = [0.0f32; FEATURE_DIM];

    for pt in 0..24 {
        let val = canon.points[pt];
        let base_me = pt * 4;
        let base_opp = 96 + pt * 4;

        if val > 0 {
            let n = val as f32;
            feat[base_me] = if val >= 1 { 1.0 } else { 0.0 };
            feat[base_me + 1] = if val >= 2 { 1.0 } else { 0.0 };
            feat[base_me + 2] = if val >= 3 { 1.0 } else { 0.0 };
            feat[base_me + 3] = if val > 3 { (n - 3.0) / 2.0 } else { 0.0 };
        } else if val < 0 {
            let n = (-val) as f32;
            feat[base_opp] = if -val >= 1 { 1.0 } else { 0.0 };
            feat[base_opp + 1] = if -val >= 2 { 1.0 } else { 0.0 };
            feat[base_opp + 2] = if -val >= 3 { 1.0 } else { 0.0 };
            feat[base_opp + 3] = if -val > 3 { (n - 3.0) / 2.0 } else { 0.0 };
        }
    }

    feat[192] = (canon.bar[0] as f32) / 2.0;
    feat[193] = (canon.bar[1] as f32) / 2.0;
    feat[194] = (canon.borne_off[0] as f32) / 15.0;
    feat[195] = (canon.borne_off[1] as f32) / 15.0;

    match board.turn {
        Player::White => {
            feat[196] = 1.0;
            feat[197] = 0.0;
        }
        Player::Black => {
            feat[196] = 0.0;
            feat[197] = 1.0;
        }
    }

    feat
}
