use backgammon_core::{
    encode_tesauro, generate_legal_turns, Board, CheckerMove, GameState, Outcome, Player,
    TurnMove, FEATURE_DIM,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn parse_player(s: &str) -> PyResult<Player> {
    match s.to_ascii_lowercase().as_str() {
        "white" | "w" => Ok(Player::White),
        "black" | "b" => Ok(Player::Black),
        _ => Err(PyValueError::new_err(format!(
            "Invalid player '{s}', expected 'white' or 'black'"
        ))),
    }
}

fn player_str(p: Player) -> &'static str {
    match p {
        Player::White => "white",
        Player::Black => "black",
    }
}

#[pyclass(name = "Board")]
#[derive(Clone)]
pub struct PyBoard {
    inner: Board,
}

#[pymethods]
impl PyBoard {
    #[new]
    #[pyo3(signature = (points=None, bar=None, borne_off=None, turn="white"))]
    fn new(
        points: Option<[i8; 24]>,
        bar: Option<[u8; 2]>,
        borne_off: Option<[u8; 2]>,
        turn: &str,
    ) -> PyResult<Self> {
        if points.is_none() && bar.is_none() && borne_off.is_none() && turn == "white" {
            return Ok(Self {
                inner: Board::initial(),
            });
        }
        let b = Board {
            points: points.unwrap_or(Board::initial().points),
            bar: bar.unwrap_or([0, 0]),
            borne_off: borne_off.unwrap_or([0, 0]),
            turn: parse_player(turn)?,
        };
        Ok(Self { inner: b })
    }

    #[staticmethod]
    fn initial() -> Self {
        Self {
            inner: Board::initial(),
        }
    }

    #[getter]
    fn points(&self) -> [i8; 24] {
        self.inner.points
    }

    #[getter]
    fn bar(&self) -> [u8; 2] {
        self.inner.bar
    }

    #[getter]
    fn borne_off(&self) -> [u8; 2] {
        self.inner.borne_off
    }

    #[getter]
    fn turn(&self) -> &'static str {
        player_str(self.inner.turn)
    }

    fn pip_count(&self, player: &str) -> PyResult<u16> {
        Ok(self.inner.pip_count(parse_player(player)?))
    }

    fn can_bear_off(&self, player: &str) -> PyResult<bool> {
        Ok(self.inner.can_bear_off(parse_player(player)?))
    }

    fn checker_count(&self, player: &str) -> PyResult<u8> {
        Ok(self.inner.checker_count(parse_player(player)?))
    }

    fn to_canonical(&self) -> Self {
        Self {
            inner: self.inner.to_canonical(),
        }
    }

    fn to_ascii(&self) -> String {
        self.inner.to_ascii()
    }

    fn to_features<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let feat = encode_tesauro(&self.inner);
        PyArray1::from_slice_bound(py, &feat)
    }

    fn legal_turns(&self, d1: u8, d2: u8) -> PyResult<Vec<PyTurnMove>> {
        if !(1..=6).contains(&d1) || !(1..=6).contains(&d2) {
            return Err(PyValueError::new_err("Dice must be in 1..=6"));
        }
        Ok(generate_legal_turns(&self.inner, [d1, d2])
            .into_iter()
            .map(|t| PyTurnMove { inner: t })
            .collect())
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Board(turn='{}', pips=({}, {}), bar={:?}, borne_off={:?})",
            player_str(self.inner.turn),
            self.inner.pip_count(Player::White),
            self.inner.pip_count(Player::Black),
            self.inner.bar,
            self.inner.borne_off
        )
    }
}

#[pyclass(name = "CheckerMove")]
#[derive(Clone)]
pub struct PyCheckerMove {
    inner: CheckerMove,
}

#[pymethods]
impl PyCheckerMove {
    #[getter]
    fn from_point(&self) -> Option<u8> {
        self.inner.from
    }

    #[getter]
    fn to_point(&self) -> Option<u8> {
        self.inner.to
    }

    #[getter]
    fn die(&self) -> u8 {
        self.inner.die
    }

    #[getter]
    fn hit(&self) -> bool {
        self.inner.hit
    }

    fn __repr__(&self) -> String {
        let f = self
            .inner
            .from
            .map_or_else(|| "bar".to_string(), |p| (p + 1).to_string());
        let t = self
            .inner
            .to
            .map_or_else(|| "off".to_string(), |p| (p + 1).to_string());
        let star = if self.inner.hit { "*" } else { "" };
        format!("{f}->{t}{star} (d{})", self.inner.die)
    }
}

#[pyclass(name = "TurnMove")]
#[derive(Clone)]
pub struct PyTurnMove {
    inner: TurnMove,
}

#[pymethods]
impl PyTurnMove {
    #[getter]
    fn moves(&self) -> Vec<PyCheckerMove> {
        self.inner
            .moves
            .iter()
            .copied()
            .map(|m| PyCheckerMove { inner: m })
            .collect()
    }

    #[getter]
    fn afterstate(&self) -> PyBoard {
        PyBoard {
            inner: self.inner.afterstate,
        }
    }

    fn __len__(&self) -> usize {
        self.inner.moves.len()
    }

    fn __repr__(&self) -> String {
        if self.inner.moves.is_empty() {
            return "TurnMove(PASS)".to_string();
        }
        let parts: Vec<String> = self
            .inner
            .moves
            .iter()
            .map(|m| PyCheckerMove { inner: *m }.__repr__())
            .collect();
        format!("TurnMove([{}])", parts.join(", "))
    }
}

#[pyclass(name = "Outcome")]
#[derive(Clone)]
pub struct PyOutcome {
    inner: Outcome,
}

#[pymethods]
impl PyOutcome {
    #[getter]
    fn winner(&self) -> &'static str {
        player_str(self.inner.winner)
    }

    #[getter]
    fn points(&self) -> u8 {
        self.inner.points
    }

    fn __repr__(&self) -> String {
        format!(
            "Outcome(winner='{}', points={})",
            player_str(self.inner.winner),
            self.inner.points
        )
    }
}

#[pyclass(name = "Game")]
pub struct PyGame {
    inner: GameState,
}

#[pymethods]
impl PyGame {
    #[new]
    #[pyo3(signature = (seed=0))]
    fn new(seed: u64) -> Self {
        Self {
            inner: GameState::new(seed),
        }
    }

    fn roll_dice(&mut self) -> [u8; 2] {
        self.inner.roll_dice()
    }

    fn set_dice(&mut self, d1: u8, d2: u8) -> PyResult<()> {
        self.inner.set_dice([d1, d2]).map_err(PyValueError::new_err)
    }

    fn legal_turns(&self) -> Vec<PyTurnMove> {
        self.inner
            .legal_turns()
            .into_iter()
            .map(|t| PyTurnMove { inner: t })
            .collect()
    }

    fn apply_turn(&mut self, turn_idx: usize) -> PyResult<()> {
        self.inner
            .apply_turn(turn_idx)
            .map_err(PyValueError::new_err)
    }

    fn is_over(&self) -> bool {
        self.inner.is_over()
    }

    fn outcome(&self) -> Option<PyOutcome> {
        self.inner.outcome().map(|o| PyOutcome { inner: o })
    }

    fn board(&self) -> PyBoard {
        PyBoard {
            inner: self.inner.board,
        }
    }

    fn current_dice(&self) -> Option<[u8; 2]> {
        self.inner.current_dice
    }

    fn turn_count(&self) -> usize {
        self.inner.history.len()
    }

    fn export_position_json(&self) -> PyResult<String> {
        self.inner
            .export_position_json()
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    #[pyo3(signature = (json_str, seed=0))]
    fn from_position_json(json_str: &str, seed: u64) -> PyResult<Self> {
        let state =
            GameState::import_position_json(json_str, seed).map_err(PyValueError::new_err)?;
        Ok(Self { inner: state })
    }

    fn export_game_json(&self) -> PyResult<String> {
        self.inner
            .export_game_json()
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    #[pyo3(signature = (json_str, seed=0))]
    fn from_game_json(json_str: &str, seed: u64) -> PyResult<Self> {
        let state = GameState::import_game_json(json_str, seed).map_err(PyValueError::new_err)?;
        Ok(Self { inner: state })
    }
}

#[pyfunction]
fn encode_afterstates<'py>(
    py: Python<'py>,
    turns: Vec<PyRef<'py, PyTurnMove>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n = turns.len();
    let mut flat = Vec::with_capacity(n * FEATURE_DIM);
    for t in &turns {
        let feat = encode_tesauro(&t.inner.afterstate);
        flat.extend_from_slice(&feat);
    }
    let arr = PyArray1::from_vec_bound(py, flat);
    arr.reshape([n, FEATURE_DIM])
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBoard>()?;
    m.add_class::<PyCheckerMove>()?;
    m.add_class::<PyTurnMove>()?;
    m.add_class::<PyOutcome>()?;
    m.add_class::<PyGame>()?;
    m.add_function(wrap_pyfunction!(encode_afterstates, m)?)?;
    Ok(())
}
