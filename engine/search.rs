use shakmaty::{Chess, Color, Move, Position, san::SanPlus};

use crate::board::{Board, ordered_moves};

pub(crate) enum SearchError {
    NoLegalMoves,
    EvaluationFailed,
    InvalidScores,
}

pub(crate) trait Evaluator {
    // Return one score per position, in the same order as the input.
    fn evaluate(&mut self, positions: &[Chess]) -> Result<Vec<f64>, SearchError>;
}

pub(crate) struct SearchResult {
    pub(crate) best_move: Move,
    pub(crate) score: f64,
    pub(crate) candidates: Vec<(String, f64)>,
    pub(crate) nodes_visited: usize,
    pub(crate) pruned_branches: usize,
    pub(crate) leaf_evaluations: usize,
}

#[derive(Default)]
struct SearchStats {
    nodes_visited: usize,
    pruned_branches: usize,
    leaf_evaluations: usize,
}

fn terminal_score(
    board: &Board,
    has_moves: bool,
    claim_draw: bool,
    win_reward: f64,
) -> Option<f64> {
    let outcome = board.terminal_outcome(has_moves, claim_draw)?;
    let score = match outcome.winner {
        Some(true) => win_reward,
        Some(false) => -win_reward,
        None => 0.0,
    };
    Some(score)
}

fn evaluate_positions(
    evaluator: &mut dyn Evaluator,
    positions: &[Chess],
) -> Result<Vec<f64>, SearchError> {
    let scores = evaluator.evaluate(positions)?;
    if scores.len() != positions.len() || scores.iter().any(|score| !score.is_finite()) {
        return Err(SearchError::InvalidScores);
    }
    Ok(scores)
}

// Score one group of siblings, keeping terminal rewards in move order.
fn evaluate_leaf_children(
    board: &mut Board,
    moves: &[Move],
    ply: usize,
    gamma: f64,
    claim_draw: bool,
    win_reward: f64,
    stats: &mut SearchStats,
    evaluator: &mut dyn Evaluator,
) -> Result<Vec<f64>, SearchError> {
    let mut scores = vec![0.0; moves.len()];
    let mut positions = Vec::new();
    let mut indexes = Vec::new();
    let terminal_discount = gamma.powf((ply - 1) as f64);
    let leaf_discount = gamma.powf(ply as f64);

    for (index, &chess_move) in moves.iter().enumerate() {
        board.play(chess_move);
        stats.nodes_visited += 1;
        let has_moves = !board.position.legal_moves().is_empty();
        if let Some(score) = terminal_score(board, has_moves, claim_draw, win_reward) {
            scores[index] = terminal_discount * score;
        } else {
            positions.push(board.position.clone());
            indexes.push(index);
        }
        board.undo();
    }

    // Flush this group even when it contains fewer positions than the cap.
    if !positions.is_empty() {
        let batch_scores = evaluate_positions(evaluator, &positions)?;
        stats.leaf_evaluations += positions.len();
        for (index, score) in indexes.into_iter().zip(batch_scores) {
            scores[index] = leaf_discount * score;
        }
    }
    Ok(scores)
}

// Scores are from White's perspective: White maximizes, Black minimizes.
// Each recursive call restores the board before returning.
fn minimax(
    board: &mut Board,
    ply: usize,
    mut alpha: f64,
    mut beta: f64,
    max_depth: usize,
    batch_size: usize,
    gamma: f64,
    claim_draw: bool,
    win_reward: f64,
    stats: &mut SearchStats,
    evaluator: &mut dyn Evaluator,
) -> Result<f64, SearchError> {
    let legal_moves = board.position.legal_moves();
    if let Some(score) = terminal_score(board, !legal_moves.is_empty(), claim_draw, win_reward) {
        // The reward is received on the move leading to this position.
        return Ok(gamma.powf((ply - 1) as f64) * score);
    }

    let maximizing = board.position.turn() == Color::White;
    let moves = ordered_moves(&board.position, &legal_moves);
    if ply + 1 == max_depth {
        let mut best = if maximizing {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let mut remaining = moves.len();
        for chunk in moves.chunks(batch_size) {
            let scores = evaluate_leaf_children(
                board, chunk, max_depth, gamma, claim_draw, win_reward, stats, evaluator,
            )?;
            remaining -= chunk.len();
            if maximizing {
                best = scores.into_iter().fold(best, f64::max);
                alpha = alpha.max(best);
            } else {
                best = scores.into_iter().fold(best, f64::min);
                beta = beta.min(best);
            }
            if alpha >= beta {
                stats.pruned_branches += remaining;
                break;
            }
        }
        return Ok(best);
    }

    let mut best = if maximizing {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    for (searched, &chess_move) in moves.iter().enumerate() {
        board.play(chess_move);
        stats.nodes_visited += 1;
        let result = minimax(
            board,
            ply + 1,
            alpha,
            beta,
            max_depth,
            batch_size,
            gamma,
            claim_draw,
            win_reward,
            stats,
            evaluator,
        );
        board.undo();
        let score = result?;

        if maximizing {
            best = best.max(score);
            alpha = alpha.max(best);
        } else {
            best = best.min(score);
            beta = beta.min(best);
        }
        // The remaining moves cannot change an ancestor's decision.
        if alpha >= beta {
            stats.pruned_branches += moves.len() - searched - 1;
            break;
        }
    }
    return Ok(best);
}

pub(crate) fn run_search(
    mut board: Board,
    max_depth: usize,
    batch_size: usize,
    top_k: usize,
    gamma: f64,
    claim_draw: bool,
    win_reward: f64,
    evaluator: &mut dyn Evaluator,
) -> Result<SearchResult, SearchError> {
    let moves = ordered_moves(&board.position, &board.position.legal_moves());
    if moves.is_empty() {
        return Err(SearchError::NoLegalMoves);
    }
    let maximizing = board.position.turn() == Color::White;
    let mut alpha = f64::NEG_INFINITY;
    let mut beta = f64::INFINITY;
    let mut best_index = 0;
    let mut best_score = if maximizing {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let mut root_scores = Vec::new();
    let mut stats = SearchStats::default();

    // At depth one the root itself is the parent of the leaves.
    let mut leaf_scores = Vec::new();
    if max_depth == 1 {
        for chunk in moves.chunks(batch_size) {
            leaf_scores.extend(evaluate_leaf_children(
                &mut board, chunk, 1, gamma, claim_draw, win_reward, &mut stats, evaluator,
            )?);
        }
    }

    // Search each root move and remember its score for the candidate list.
    for (index, &chess_move) in moves.iter().enumerate() {
        let score = if max_depth == 1 {
            leaf_scores[index]
        } else {
            board.play(chess_move);
            stats.nodes_visited += 1;
            let result = minimax(
                &mut board, 1, alpha, beta, max_depth, batch_size, gamma, claim_draw, win_reward,
                &mut stats, evaluator,
            );
            board.undo();
            result?
        };

        root_scores.push((index, score));
        let improves = if maximizing {
            score > best_score
        } else {
            score < best_score
        };
        if improves {
            best_index = index;
            best_score = score;
        }
        if maximizing {
            alpha = alpha.max(best_score);
        } else {
            beta = beta.min(best_score);
        }
    }

    root_scores.sort_by(|left, right| {
        // Scores of other root moves may be bounds after pruning.
        if left.0 == right.0 {
            return std::cmp::Ordering::Equal;
        }
        if left.0 == best_index {
            return std::cmp::Ordering::Less;
        }
        if right.0 == best_index {
            return std::cmp::Ordering::Greater;
        }
        let score_order = if maximizing {
            right.1.total_cmp(&left.1)
        } else {
            left.1.total_cmp(&right.1)
        };
        return score_order.then(left.0.cmp(&right.0));
    });
    let mut candidates = Vec::new();
    for (index, score) in root_scores.into_iter().take(top_k) {
        let san = SanPlus::from_move(board.position.clone(), moves[index]).to_string();
        candidates.push((san, score));
    }
    return Ok(SearchResult {
        best_move: moves[best_index],
        score: best_score,
        candidates,
        nodes_visited: stats.nodes_visited,
        pruned_branches: stats.pruned_branches,
        leaf_evaluations: stats.leaf_evaluations,
    });
}
