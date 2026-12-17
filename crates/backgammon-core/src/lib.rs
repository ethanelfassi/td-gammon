pub mod board;
pub mod features;
pub mod game;
pub mod moves;

pub use board::{Board, Player};
pub use features::{encode_tesauro, FEATURE_DIM};
pub use game::{GameRecord, GameState, Outcome, PositionSnapshot, TurnRecord};
pub use moves::{generate_legal_turns, CheckerMove, TurnMove};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_board_valid_and_pip_count() {
        let b = Board::initial();
        assert!(b.is_valid());
        assert_eq!(b.pip_count(Player::White), 167);
        assert_eq!(b.pip_count(Player::Black), 167);
        assert!(!b.can_bear_off(Player::White));
        assert!(!b.can_bear_off(Player::Black));
    }

    #[test]
    fn canonical_flip_preserves_pip_counts() {
        let mut b = Board::initial();
        b.turn = Player::Black;
        b.points[0] = -1;
        b.points[1] = -1;
        b.bar[1] = 1;
        b.borne_off[0] = 2;
        b.points[5] -= 2;

        let c = b.to_canonical();
        assert_eq!(c.turn, Player::White);
        assert_eq!(c.pip_count(Player::White), b.pip_count(Player::Black));
        assert_eq!(c.pip_count(Player::Black), b.pip_count(Player::White));
        assert_eq!(c.bar, [b.bar[1], b.bar[0]]);
        assert_eq!(c.borne_off, [b.borne_off[1], b.borne_off[0]]);
    }

    #[test]
    fn forced_bar_entry_and_hitting() {
        let mut b = Board::empty(Player::White);
        b.bar[0] = 1;
        b.points[5] = 14;
        // Black blot on point 21 (White enters with die 3 -> 24-3=21), point 20 blocked by Black
        b.points[21] = -1;
        b.points[20] = -2;
        b.points[18] = -12;
        assert!(b.is_valid());

        let turns = generate_legal_turns(&b, [3, 4]);
        // Die 4 enters at 20 (blocked!). Die 3 enters at 21 (hits blot!). Then die 4 moves from 21->17 or 5->1.
        assert!(!turns.is_empty());
        for t in &turns {
            assert_eq!(t.moves.len(), 2);
            assert_eq!(t.moves[0].from, None);
            assert_eq!(t.moves[0].to, Some(21));
            assert!(t.moves[0].hit);
            assert_eq!(t.afterstate.bar[1], 1);
            assert_eq!(t.afterstate.bar[0], 0);
        }
    }

    #[test]
    fn double_allows_four_moves() {
        let b = Board::initial();
        let turns = generate_legal_turns(&b, [6, 6]);
        assert!(!turns.is_empty());
        for t in &turns {
            assert_eq!(t.moves.len(), 4);
            assert!(t.moves.iter().all(|m| m.die == 6));
        }
    }

    #[test]
    fn must_use_max_dice_and_higher_die_when_only_one_playable() {
        // White has 1 checker on point 7, rest borne off; Black blocks points 2, 3, 4, 5, 1, 0 except point 1 (with 6) and point 4 (with 3).
        // Let's test: White on point 6, Black blocks 0,1,2,4,5 (point 3 open for die 3, point 1 blocked for die 5; wait if White moves 6->3 with 3, can it move 3->... no 5 blocked).
        // Better: White has 1 checker on point 10. Black blocks 0..6 except 5 (die 5) and 7 (die 3).
        // Actually let's test forced higher die: White has 1 checker on point 8, 14 borne off.
        // Black blocks point 3 (so die 5 from 8->3 is blocked? No, let's make BOTH 3 and 5 open from 8, but from 5 and 3 further moves are blocked).
        // If White is on 8, die 5 -> point 3, die 3 -> point 5. Block point 0 (3-3=0 and 5-5=0).
        // Then from 8, White can ONLY play 1 die: either 5 (8->3) or 3 (8->5). Must play 5!
        let mut b = Board::empty(Player::White);
        b.points[8] = 1;
        b.borne_off[0] = 14;
        b.points[0] = -2; // blocks 3-3=0 and 5-5=0
        b.points[18] = -13;
        assert!(b.is_valid());

        let turns = generate_legal_turns(&b, [3, 5]);
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].moves.len(), 1);
        assert_eq!(turns[0].moves[0].die, 5);
        assert_eq!(turns[0].moves[0].to, Some(3));
    }

    #[test]
    fn bearing_off_exact_and_overroll_rules() {
        let mut b = Board::empty(Player::White);
        b.points[3] = 1; // point "4" (index 3)
        b.points[1] = 1; // point "2" (index 1)
        b.borne_off[0] = 13;
        b.points[18] = -15;
        assert!(b.is_valid());
        assert!(b.can_bear_off(Player::White));

        // Roll [6, 5]: 6 must bear off index 3 (highest checker), then 5 bears off index 1.
        let turns = generate_legal_turns(&b, [6, 5]);
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].moves.len(), 2);
        assert_eq!(turns[0].afterstate.borne_off[0], 15);
    }

    #[test]
    fn blocked_player_passes_turn() {
        let mut b = Board::empty(Player::White);
        b.bar[0] = 2;
        b.points[5] = 13;
        // Block all White entry points 18..24
        for pt in 18..24 {
            b.points[pt] = -2;
        }
        b.points[17] = -3;
        assert!(b.is_valid());

        let turns = generate_legal_turns(&b, [4, 2]);
        assert_eq!(turns.len(), 1);
        assert!(turns[0].moves.is_empty());
        assert_eq!(turns[0].afterstate.turn, Player::Black);
    }

    #[test]
    fn normal_gammon_and_backgammon_outcomes() {
        let mut g = GameState::new(1);
        // Normal: White 15 off, Black 1 off
        g.board = Board::empty(Player::Black);
        g.board.borne_off = [15, 1];
        g.board.points[20] = -14;
        assert_eq!(
            g.outcome(),
            Some(Outcome {
                winner: Player::White,
                points: 1
            })
        );

        // Gammon: White 15 off, Black 0 off, no Black on bar or White home (0..6)
        g.board.borne_off = [15, 0];
        g.board.points[20] = -15;
        assert_eq!(
            g.outcome(),
            Some(Outcome {
                winner: Player::White,
                points: 2
            })
        );

        // Backgammon: Black has checker in White home (point 2)
        g.board.points[20] = -14;
        g.board.points[2] = -1;
        assert_eq!(
            g.outcome(),
            Some(Outcome {
                winner: Player::White,
                points: 3
            })
        );

        // Backgammon: Black has checker on bar
        g.board.points[2] = 0;
        g.board.bar[1] = 1;
        assert_eq!(
            g.outcome(),
            Some(Outcome {
                winner: Player::White,
                points: 3
            })
        );
    }

    #[test]
    fn json_round_trip_game_and_position() {
        let mut g = GameState::new(42);
        for _ in 0..6 {
            if g.is_over() {
                break;
            }
            g.roll_dice();
            let turns = g.legal_turns();
            assert!(!turns.is_empty());
            g.apply_turn(0).unwrap();
        }
        let pos_json = g.export_position_json().unwrap();
        let g_pos = GameState::import_position_json(&pos_json, 99).unwrap();
        assert_eq!(g.board, g_pos.board);

        let game_json = g.export_game_json().unwrap();
        let g_full = GameState::import_game_json(&game_json, 99).unwrap();
        assert_eq!(g.board, g_full.board);
        assert_eq!(g.history, g_full.history);
    }

    #[test]
    fn tesauro_features_shape_and_turn_bits() {
        let b = Board::initial();
        let f = encode_tesauro(&b);
        assert_eq!(f.len(), FEATURE_DIM);
        assert_eq!(f[196], 1.0);
        assert_eq!(f[197], 0.0);

        let mut b2 = b;
        b2.turn = Player::Black;
        let f2 = encode_tesauro(&b2);
        assert_eq!(f2[196], 0.0);
        assert_eq!(f2[197], 1.0);
        // Canonical point values should match since initial board is symmetric
        assert_eq!(f[0..196], f2[0..196]);
    }
}
