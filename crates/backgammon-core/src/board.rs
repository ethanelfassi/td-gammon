use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Player {
    White,
    Black,
}

impl Player {
    #[inline]
    pub fn opponent(self) -> Player {
        match self {
            Player::White => Player::Black,
            Player::Black => Player::White,
        }
    }

    #[inline]
    pub fn idx(self) -> usize {
        match self {
            Player::White => 0,
            Player::Black => 1,
        }
    }

    #[inline]
    pub fn sign(self) -> i8 {
        match self {
            Player::White => 1,
            Player::Black => -1,
        }
    }
}

/// Absolute board representation:
/// - `points[i] > 0`: White checkers on point `i` (White moves 23 -> 0, home board 0..=5).
/// - `points[i] < 0`: Black checkers on point `i` (Black moves 0 -> 23, home board 18..=23).
/// - `bar`: `[white_bar, black_bar]`.
/// - `borne_off`: `[white_off, black_off]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Board {
    pub points: [i8; 24],
    pub bar: [u8; 2],
    pub borne_off: [u8; 2],
    pub turn: Player,
}

impl Default for Board {
    fn default() -> Self {
        Self::initial()
    }
}

impl Board {
    pub fn initial() -> Self {
        let mut points = [0i8; 24];
        // White (+) moves 23 -> 0
        points[23] = 2;
        points[12] = 5;
        points[7] = 3;
        points[5] = 5;

        // Black (-) moves 0 -> 23
        points[0] = -2;
        points[11] = -5;
        points[16] = -3;
        points[18] = -5;

        Self {
            points,
            bar: [0, 0],
            borne_off: [0, 0],
            turn: Player::White,
        }
    }

    pub fn empty(turn: Player) -> Self {
        Self {
            points: [0; 24],
            bar: [0, 0],
            borne_off: [0, 0],
            turn,
        }
    }

    pub fn pip_count(&self, player: Player) -> u16 {
        let mut pips = 0u16;
        match player {
            Player::White => {
                for (i, &count) in self.points.iter().enumerate() {
                    if count > 0 {
                        pips += (count as u16) * (i as u16 + 1);
                    }
                }
                pips += (self.bar[0] as u16) * 25;
            }
            Player::Black => {
                for (i, &count) in self.points.iter().enumerate() {
                    if count < 0 {
                        pips += ((-count) as u16) * (24 - i as u16);
                    }
                }
                pips += (self.bar[1] as u16) * 25;
            }
        }
        pips
    }

    pub fn can_bear_off(&self, player: Player) -> bool {
        if self.bar[player.idx()] > 0 {
            return false;
        }
        match player {
            Player::White => self.points[6..24].iter().all(|&c| c <= 0),
            Player::Black => self.points[0..18].iter().all(|&c| c >= 0),
        }
    }

    pub fn checker_count(&self, player: Player) -> u8 {
        let mut total = self.bar[player.idx()] + self.borne_off[player.idx()];
        for &c in &self.points {
            match player {
                Player::White if c > 0 => total += c as u8,
                Player::Black if c < 0 => total += (-c) as u8,
                _ => {}
            }
        }
        total
    }

    /// Returns a canonical board from the active player's perspective (always White to move).
    pub fn to_canonical(&self) -> Self {
        match self.turn {
            Player::White => *self,
            Player::Black => {
                let mut points = [0i8; 24];
                for i in 0..24 {
                    points[23 - i] = -self.points[i];
                }
                Self {
                    points,
                    bar: [self.bar[1], self.bar[0]],
                    borne_off: [self.borne_off[1], self.borne_off[0]],
                    turn: Player::White,
                }
            }
        }
    }

    pub fn is_valid(&self) -> bool {
        self.checker_count(Player::White) == 15 && self.checker_count(Player::Black) == 15
    }

    pub fn to_ascii(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Turn: {:?} | Pips W:{} B:{} | Bar W:{} B:{} | Off W:{} B:{}",
            self.turn,
            self.pip_count(Player::White),
            self.pip_count(Player::Black),
            self.bar[0],
            self.bar[1],
            self.borne_off[0],
            self.borne_off[1]
        );
        let _ = writeln!(out, " 13 14 15 16 17 18 | BAR | 19 20 21 22 23 24");
        let _ = writeln!(out, "+------------------+-----+------------------+");
        for row in 0..5 {
            let _ = write!(out, "|");
            for pt in 12..18 {
                let _ = write!(out, "{}", Self::cell(self.points[pt], row));
            }
            let _ = write!(out, "| {} |", Self::bar_cell(self.bar[1], 'B', row));
            for pt in 18..24 {
                let _ = write!(out, "{}", Self::cell(self.points[pt], row));
            }
            let _ = writeln!(out, "|");
        }
        let _ = writeln!(out, "|                  |     |                  |");
        for row in (0..5).rev() {
            let _ = write!(out, "|");
            for pt in (6..12).rev() {
                let _ = write!(out, "{}", Self::cell(self.points[pt], row));
            }
            let _ = write!(out, "| {} |", Self::bar_cell(self.bar[0], 'W', row));
            for pt in (0..6).rev() {
                let _ = write!(out, "{}", Self::cell(self.points[pt], row));
            }
            let _ = writeln!(out, "|");
        }
        let _ = writeln!(out, "+------------------+-----+------------------+");
        let _ = writeln!(out, " 12 11 10  9  8  7 | BAR |  6  5  4  3  2  1");
        out
    }

    fn cell(val: i8, row: usize) -> String {
        let abs = val.unsigned_abs() as usize;
        if abs <= row {
            "   ".to_string()
        } else if row == 4 && abs > 5 {
            format!(" {:<2}", abs)
        } else if val > 0 {
            " W ".to_string()
        } else {
            " B ".to_string()
        }
    }

    fn bar_cell(count: u8, ch: char, row: usize) -> String {
        let abs = count as usize;
        if abs <= row {
            "   ".to_string()
        } else if row == 4 && abs > 5 {
            format!(" {:<2}", abs)
        } else {
            format!(" {} ", ch)
        }
    }
}
