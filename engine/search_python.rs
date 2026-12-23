use pyo3::{exceptions::PyValueError, prelude::*, types::PyByteArray};
use shakmaty::Chess;

use crate::board::{Board, Move, POSITION_BYTES, encode};
use crate::search::{Evaluator, SearchError, run_search};

type PythonSearchResult = (Move, f64, Vec<(String, f64)>, usize, usize, usize);

struct PythonEvaluator {
    callback: Py<PyAny>,
    error: Option<PyErr>,
}

impl Evaluator for PythonEvaluator {
    fn evaluate(&mut self, positions: &[Chess]) -> Result<Vec<f64>, SearchError> {
        let mut encoded = Vec::with_capacity(positions.len() * POSITION_BYTES);
        for position in positions {
            encode(position, &mut encoded);
        }

        let result = Python::attach(|py| {
            let argument = PyByteArray::new(py, &encoded);
            let output = self.callback.call1(py, (argument,))?;
            output.extract::<Vec<f64>>(py)
        });

        match result {
            Ok(scores) => Ok(scores),
            Err(error) => {
                self.error = Some(error);
                Err(SearchError::EvaluationFailed)
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (board, evaluator, *, depth, batch_size, top_k, gamma, claim_draw, win_reward))]
pub(crate) fn search(
    py: Python<'_>,
    board: PyRef<'_, Board>,
    evaluator: Py<PyAny>,
    depth: usize,
    batch_size: usize,
    top_k: usize,
    gamma: f64,
    claim_draw: bool,
    win_reward: f64,
) -> PyResult<PythonSearchResult> {
    if depth == 0 || batch_size == 0 {
        return Err(PyValueError::new_err(
            "Search depth and batch size must be positive.",
        ));
    }

    let board_snapshot = (*board).clone();
    drop(board);
    let mut evaluator = PythonEvaluator {
        callback: evaluator,
        error: None,
    };

    // Let Rust search without holding Python's lock between model calls.
    let result = py.detach(|| {
        run_search(
            board_snapshot,
            depth,
            batch_size,
            top_k,
            gamma,
            claim_draw,
            win_reward,
            &mut evaluator,
        )
    });
    match result {
        Ok(result) => {
            return Ok((
                Move::from(result.best_move),
                result.score,
                result.candidates,
                result.nodes_visited,
                result.pruned_branches,
                result.leaf_evaluations,
            ));
        }
        Err(SearchError::NoLegalMoves) => {
            return Err(PyValueError::new_err(
                "No legal moves available in the current position.",
            ));
        }
        Err(SearchError::InvalidScores) => {
            return Err(PyValueError::new_err(
                "Expected one finite score per position.",
            ));
        }
        Err(SearchError::EvaluationFailed) => {
            return Err(evaluator.error.expect("failed evaluator reports its error"));
        }
    }
}
