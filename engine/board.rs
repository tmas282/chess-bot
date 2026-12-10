use std::cmp::Reverse;

use pyo3::{exceptions::PyValueError, prelude::*, types::PyByteArray};
use shakmaty::{
    Castles, CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Move as ChessMove, Position,
    Role, Square, fen::Fen, san::SanPlus, uci::UciMove,
};

pub(crate) const POSITION_BYTES: usize = 17 * 64;
const ROLES: [Role; 6] = [
    Role::Pawn,
    Role::Knight,
    Role::Bishop,
    Role::Rook,
    Role::Queen,
    Role::King,
];

#[pyclass(module = "chess._native", frozen, eq, hash, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Move(UciMove);

impl From<ChessMove> for Move {
    fn from(m: ChessMove) -> Self {
        Self(UciMove::from_standard(m))
    }
}

#[pymethods]
impl Move {
    #[staticmethod]
    fn from_uci(text: &str) -> PyResult<Self> {
        match text.parse::<UciMove>() {
            Ok(m @ UciMove::Normal { from, to, .. }) if from != to => Ok(Self(m)),
            _ => Err(PyValueError::new_err(format!("Invalid UCI move: {text}"))),
        }
    }

    #[getter]
    fn from_square(&self) -> Option<u32> {
        self.0.from().map(u32::from)
    }

    #[getter]
    fn to_square(&self) -> Option<u32> {
        self.0.to().map(u32::from)
    }

    #[getter]
    fn promotion(&self) -> Option<u32> {
        self.0.promotion().map(|role| role as u32)
    }

    fn uci(&self) -> String {
        self.0.to_string()
    }

    fn __str__(&self) -> String {
        self.uci()
    }

    fn __repr__(&self) -> String {
        format!("Move.from_uci('{}')", self.0)
    }
}

#[pyclass(module = "chess._native", frozen)]
pub(crate) struct Piece(shakmaty::Piece);

#[pymethods]
impl Piece {
    #[getter]
    fn color(&self) -> bool {
        self.0.color == Color::White
    }

    #[getter]
    fn piece_type(&self) -> u32 {
        self.0.role as u32
    }

    fn symbol(&self) -> char {
        self.0.char()
    }
}

#[pyclass(module = "chess._native", frozen)]
pub(crate) struct Outcome {
    #[pyo3(get)]
    pub(crate) winner: Option<bool>,
    #[pyo3(get)]
    reason: &'static str,
}

impl Outcome {
    fn draw(reason: &'static str) -> Self {
        Self {
            winner: None,
            reason,
        }
    }
}

#[pymethods]
impl Outcome {
    fn result(&self) -> &'static str {
        match self.winner {
            Some(true) => "1-0",
            Some(false) => "0-1",
            None => "1/2-1/2",
        }
    }
}

#[pyclass(module = "chess._native", skip_from_py_object)]
#[derive(Clone, Default)]
pub(crate) struct Board {
    pub(crate) position: Chess,
    history: Vec<(Chess, ChessMove)>,
}

fn color(white: bool) -> Color {
    if white { Color::White } else { Color::Black }
}

fn parse_fen(text: &str) -> PyResult<Chess> {
    let fen = text
        .parse::<Fen>()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut setup = fen.into_setup();
    // Normalize stale castling flags, as in the Python board's FEN reader.
    if let Err(castles) = Castles::from_setup(&setup, CastlingMode::Standard) {
        setup.castling_rights = castles.castling_rights();
    }
    use shakmaty::FromSetup;
    Chess::from_setup(setup, CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn encode(position: &Chess, buffer: &mut Vec<u8>) {
    encode_planes(
        position.board(),
        position.turn(),
        position.castles(),
        buffer,
    );
}

#[pyfunction]
pub(crate) fn encode_fen<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyByteArray>> {
    // The supervised dataset can contain diagrams with no legal game history.
    let setup = text
        .parse::<Fen>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?
        .into_setup();
    let castles =
        Castles::from_setup(&setup, CastlingMode::Standard).unwrap_or_else(std::convert::identity);
    let mut buffer = Vec::with_capacity(POSITION_BYTES);
    encode_planes(&setup.board, setup.turn, &castles, &mut buffer);
    Ok(PyByteArray::new(py, &buffer))
}

fn encode_planes(board: &shakmaty::Board, turn: Color, castles: &Castles, buffer: &mut Vec<u8>) {
    let start = buffer.len();
    buffer.resize(start + POSITION_BYTES, 0);
    for (offset, color) in [(0, Color::White), (6, Color::Black)] {
        for (index, role) in ROLES.into_iter().enumerate() {
            for square in board.by_color(color) & board.by_role(role) {
                buffer[start + (offset + index) * 64 + usize::from(square)] = 1;
            }
        }
    }

    let flags = [
        turn == Color::White,
        castles.has(Color::White, CastlingSide::QueenSide),
        castles.has(Color::White, CastlingSide::KingSide),
        castles.has(Color::Black, CastlingSide::QueenSide),
        castles.has(Color::Black, CastlingSide::KingSide),
    ];
    for (index, flag) in flags.into_iter().enumerate() {
        let start = start + (12 + index) * 64;
        buffer[start..start + 64].fill(u8::from(flag));
    }
}

pub(crate) fn ordered_moves(position: &Chess, legal: &[ChessMove]) -> Vec<ChessMove> {
    let in_check = position.is_check();
    let key = |m| {
        let (group, from, to, promotion) = match m {
            ChessMove::Normal {
                role: Role::Pawn,
                from,
                to,
                capture,
                promotion,
            } => {
                let group = if capture.is_some() {
                    3
                } else if (i32::from(from) - i32::from(to)).abs() == 16 {
                    5
                } else {
                    4
                };
                (group, from, to, promotion.map_or(0, |role| role as u32))
            }
            ChessMove::Normal { role, from, to, .. } => {
                (u8::from(!(in_check && role == Role::King)), from, to, 0)
            }
            ChessMove::Castle { king, rook } => (2, king, rook, 0),
            ChessMove::EnPassant { from, to } => (6, from, to, 0),
            ChessMove::Put { .. } => unreachable!("standard chess has no drops"),
        };
        (
            group,
            Reverse(from as u32),
            Reverse(to as u32),
            Reverse(promotion),
        )
    };
    let mut ordered = legal.to_vec();
    ordered.sort_unstable_by_key(|&m| key(m));
    ordered
}

impl Board {
    pub(crate) fn play(&mut self, m: ChessMove) {
        let previous = self.position.clone();
        self.position.play_unchecked(m);
        self.history.push((previous, m));
    }

    pub(crate) fn undo(&mut self) -> Option<ChessMove> {
        let (previous, m) = self.history.pop()?;
        self.position = previous;
        Some(m)
    }

    fn resolve(&self, m: &Move) -> PyResult<ChessMove> {
        m.0.to_move(&self.position)
            .map_err(|_| PyValueError::new_err(format!("Illegal move: {}", m.0)))
    }

    fn repeated_prior_positions(
        &self,
        position: &Chess,
        plies_ahead: usize,
    ) -> impl Iterator<Item = &Chess> {
        self.history
            .iter()
            .rev()
            .take((position.halfmoves() as usize).saturating_sub(plies_ahead))
            .skip(1 - plies_ahead % 2)
            .step_by(2)
            .map(|(prior, _)| prior)
    }

    fn basic_outcome(&self, has_moves: bool) -> Option<Outcome> {
        if !has_moves && self.position.is_check() {
            return Some(Outcome {
                winner: Some(self.position.turn() == Color::Black),
                reason: "Checkmate",
            });
        }
        let reason = if self.position.is_insufficient_material() {
            "Insufficient Material"
        } else if !has_moves {
            "Stalemate"
        } else if self.position.halfmoves() >= 150 {
            "Seventyfive Moves"
        } else if self.is_repetition(5) {
            "Fivefold Repetition"
        } else {
            return None;
        };
        Some(Outcome::draw(reason))
    }

    pub(crate) fn terminal_outcome(&self, has_moves: bool, claim_draw: bool) -> Option<Outcome> {
        self.basic_outcome(has_moves).or_else(|| {
            if !claim_draw {
                return None;
            }
            if self.position.halfmoves() >= 100 {
                Some(Outcome::draw("Fifty Moves"))
            } else if self.is_repetition(3) {
                Some(Outcome::draw("Threefold Repetition"))
            } else {
                None
            }
        })
    }

    fn can_claim_next_move(&self, legal: &[ChessMove], fifty_moves: bool) -> bool {
        let halfmoves = self.position.halfmoves();
        if (fifty_moves && halfmoves != 99) || (!fifty_moves && halfmoves < 7) {
            return false;
        }
        legal.iter().copied().any(|m| {
            let mut successor = self.position.clone();
            successor.play_unchecked(m);
            if fifty_moves {
                successor.halfmoves() >= 100 && !successor.legal_moves().is_empty()
            } else {
                self.repeated_prior_positions(&successor, 1)
                    .filter(|&prior| *prior == successor)
                    .nth(1)
                    .is_some()
            }
        })
    }
}

#[pymethods]
impl Board {
    #[new]
    #[pyo3(signature = (fen=None))]
    fn new(fen: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            position: fen.map(parse_fen).transpose()?.unwrap_or_default(),
            history: Vec::new(),
        })
    }

    #[pyo3(signature = (*, stack=true))]
    fn copy(&self, stack: bool) -> Self {
        if stack {
            self.clone()
        } else {
            Self {
                position: self.position.clone(),
                history: Vec::new(),
            }
        }
    }

    fn fen(&self) -> String {
        Fen::from_position(&self.position, EnPassantMode::Legal).to_string()
    }

    fn set_fen(&mut self, text: &str) -> PyResult<()> {
        self.position = parse_fen(text)?;
        self.history.clear();
        Ok(())
    }

    fn reset(&mut self) {
        self.position = Chess::new();
        self.history.clear();
    }

    #[getter]
    fn turn(&self) -> bool {
        self.position.turn() == Color::White
    }

    #[getter]
    fn fullmove_number(&self) -> u32 {
        self.position.fullmoves().get()
    }

    #[getter]
    fn legal_moves(&self) -> Vec<Move> {
        ordered_moves(&self.position, &self.position.legal_moves())
            .into_iter()
            .map(Move::from)
            .collect()
    }

    #[getter]
    fn move_stack(&self) -> Vec<Move> {
        self.history.iter().map(|&(_, m)| Move::from(m)).collect()
    }

    fn piece_at(&self, square: u32) -> Option<Piece> {
        (square < 64)
            .then(|| Square::new(square))
            .and_then(|sq| self.position.board().piece_at(sq))
            .map(Piece)
    }

    fn pieces(&self, piece_type: usize, white: bool) -> Vec<u32> {
        let Some(role) = piece_type.checked_sub(1).and_then(|index| ROLES.get(index)) else {
            return Vec::new();
        };
        (self.position.board().by_color(color(white)) & self.position.board().by_role(*role))
            .into_iter()
            .map(u32::from)
            .collect()
    }

    fn king(&self, white: bool) -> Option<u32> {
        self.position.board().king_of(color(white)).map(u32::from)
    }

    fn is_check(&self) -> bool {
        self.position.is_check()
    }

    fn is_legal(&self, m: &Move) -> bool {
        m.0.to_move(&self.position).is_ok()
    }

    fn is_en_passant(&self, m: &Move) -> bool {
        matches!(m.0.to_move(&self.position), Ok(ChessMove::EnPassant { .. }))
    }

    fn san(&self, m: &Move) -> PyResult<String> {
        Ok(SanPlus::from_move(self.position.clone(), self.resolve(m)?).to_string())
    }

    fn parse_san(&self, text: &str) -> PyResult<Move> {
        let text = text.replace('0', "O");
        let san = text
            .parse::<SanPlus>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        san.san
            .to_move(&self.position)
            .map(Move::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn push(&mut self, m: &Move) -> PyResult<()> {
        self.play(self.resolve(m)?);
        Ok(())
    }

    fn push_san(&mut self, text: &str) -> PyResult<Move> {
        let m = self.parse_san(text)?;
        self.push(&m)?;
        Ok(m)
    }

    fn pop(&mut self) -> PyResult<Move> {
        self.undo()
            .map(Move::from)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("No moves to undo"))
    }

    #[pyo3(signature = (count=3))]
    fn is_repetition(&self, count: usize) -> bool {
        count <= 1
            || self
                .repeated_prior_positions(&self.position, 0)
                .filter(|&prior| *prior == self.position)
                .nth(count - 2)
                .is_some()
    }

    #[pyo3(signature = (*, claim_draw=false))]
    fn outcome(&self, claim_draw: bool) -> Option<Outcome> {
        let legal = self.position.legal_moves();
        if let Some(outcome) = self.basic_outcome(!legal.is_empty()) {
            return Some(outcome);
        }
        if claim_draw {
            if self.position.halfmoves() >= 100 || self.can_claim_next_move(&legal, true) {
                return Some(Outcome::draw("Fifty Moves"));
            }
            if self.is_repetition(3) || self.can_claim_next_move(&legal, false) {
                return Some(Outcome::draw("Threefold Repetition"));
            }
        }
        None
    }

    fn encode<'py>(&self, py: Python<'py>) -> Bound<'py, PyByteArray> {
        let mut buffer = Vec::with_capacity(POSITION_BYTES);
        encode(&self.position, &mut buffer);
        PyByteArray::new(py, &buffer)
    }
}
