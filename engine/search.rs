use std::{cell::RefCell, rc::Rc};

use pyo3::{exceptions::PyValueError, prelude::*, types::PyByteArray};
use shakmaty::{Color, Move as ChessMove, Position, san::SanPlus};

use crate::board::{Board, Move, encode, ordered_moves};

type NodeRef = Rc<RefCell<Node>>;
type SearchOutput = (Move, f64, Vec<(String, f64)>, usize, usize, usize);

struct Parent {
    node: NodeRef,
    move_index: usize,
}

struct Node {
    parent: Option<Parent>,
    moves: Vec<ChessMove>,
    ply: usize,
    maximizing: bool,
    alpha: f64,
    beta: f64,
    next_move: usize,
    pending: usize,
    best: Option<(usize, f64)>,
    root_scores: Vec<(usize, f64)>,
    pruned: bool,
    resolved: bool,
}

impl Node {
    fn new(
        parent: Option<Parent>,
        moves: Vec<ChessMove>,
        ply: usize,
        maximizing: bool,
        alpha: f64,
        beta: f64,
    ) -> NodeRef {
        Rc::new(RefCell::new(Self {
            parent,
            moves,
            ply,
            maximizing,
            alpha,
            beta,
            next_move: 0,
            pending: 0,
            best: None,
            root_scores: Vec::new(),
            pruned: false,
            resolved: false,
        }))
    }

    fn prune(&mut self, pruned_branches: &mut usize) {
        *pruned_branches += self.moves.len() - self.next_move;
        self.next_move = self.moves.len();
        self.pruned = true;
    }

    fn apply_score(&mut self, move_index: usize, score: f64, pruned_branches: &mut usize) {
        if self.pruned || self.resolved {
            return;
        }
        if self.parent.is_none() {
            self.root_scores.push((move_index, score));
        }
        let better = match self.best {
            None => true,
            Some((index, best)) if score == best => move_index < index,
            Some((_, best)) if self.maximizing => score > best,
            Some((_, best)) => score < best,
        };
        if better {
            self.best = Some((move_index, score));
        }
        if self.maximizing {
            self.alpha = self.alpha.max(score);
        } else {
            self.beta = self.beta.min(score);
        }
        if self.alpha >= self.beta {
            self.prune(pruned_branches);
        }
    }
}

fn resolve_upward(mut current: NodeRef, pruned_branches: &mut usize) {
    loop {
        let (parent, move_index, best) = {
            let mut node = current.borrow_mut();
            if node.resolved || node.pending != 0 || node.next_move < node.moves.len() {
                return;
            }
            node.resolved = true;
            let Some(parent) = &node.parent else {
                return;
            };
            (parent.node.clone(), parent.move_index, node.best)
        };
        {
            let mut node = parent.borrow_mut();
            node.pending -= 1;
            if let Some((_, score)) = best {
                node.apply_score(move_index, score, pruned_branches);
            }
        }
        current = parent;
    }
}

struct PendingLeaf {
    parent: NodeRef,
    move_index: usize,
    ply: usize,
}

#[derive(Default)]
struct SearchStats {
    nodes_visited: usize,
    pruned_branches: usize,
    leaf_batches: usize,
}

struct SearchOptions {
    depth: usize,
    batch_size: usize,
    top_k: usize,
    gamma: f64,
    claim_draw: bool,
    win_reward: f64,
}

fn run_search(
    mut board: Board,
    options: SearchOptions,
    evaluate: impl Fn(&[u8]) -> PyResult<Vec<f64>>,
) -> PyResult<SearchOutput> {
    let moves = ordered_moves(&board.position, &board.position.legal_moves());
    if moves.is_empty() {
        return Err(PyValueError::new_err(
            "No legal moves available in the current position.",
        ));
    }

    let maximizing = board.position.turn() == Color::White;
    let root = Node::new(None, moves, 0, maximizing, f64::NEG_INFINITY, f64::INFINITY);
    let mut stack = vec![Rc::clone(&root)];
    let mut leaves: Vec<PendingLeaf> = Vec::new();
    let mut encoded = Vec::new();
    let mut stats = SearchStats::default();
    let discount: Vec<f64> = (0..=options.depth)
        .map(|ply| options.gamma.powf(ply as f64))
        .collect();

    while !stack.is_empty() || !leaves.is_empty() {
        while let Some(current) = stack.last().cloned() {
            if leaves.len() == options.batch_size {
                break;
            }
            let mut node = current.borrow_mut();
            if node.resolved || node.next_move == node.moves.len() {
                stack.pop();
                if node.parent.is_some() {
                    board.undo();
                }
                drop(node);
                resolve_upward(current, &mut stats.pruned_branches);
                continue;
            }

            let move_index = node.next_move;
            node.next_move += 1;
            board.play(node.moves[move_index]);
            stats.nodes_visited += 1;
            let legal = board.position.legal_moves();

            if let Some(outcome) = board.terminal_outcome(!legal.is_empty(), options.claim_draw) {
                let score = match outcome.winner {
                    Some(true) => options.win_reward,
                    Some(false) => -options.win_reward,
                    None => 0.0,
                };
                board.undo();
                let score = discount[node.ply] * score;
                node.apply_score(move_index, score, &mut stats.pruned_branches);
            } else if node.ply + 1 == options.depth {
                encode(&board.position, &mut encoded);
                board.undo();
                node.pending += 1;
                leaves.push(PendingLeaf {
                    parent: current.clone(),
                    move_index,
                    ply: node.ply + 1,
                });
            } else {
                node.pending += 1;
                let child = Node::new(
                    Some(Parent {
                        node: current.clone(),
                        move_index,
                    }),
                    ordered_moves(&board.position, &legal),
                    node.ply + 1,
                    !node.maximizing,
                    node.alpha,
                    node.beta,
                );
                stack.push(child);
            }
        }

        if !leaves.is_empty() {
            let scores = evaluate(&encoded)?;
            if scores.len() != leaves.len() || scores.iter().any(|score| !score.is_finite()) {
                return Err(PyValueError::new_err(
                    "Expected one finite score per leaf position.",
                ));
            }
            stats.leaf_batches += 1;
            for (leaf, score) in leaves.drain(..).zip(scores) {
                {
                    let mut parent = leaf.parent.borrow_mut();
                    parent.pending -= 1;
                    parent.apply_score(
                        leaf.move_index,
                        discount[leaf.ply] * score,
                        &mut stats.pruned_branches,
                    );
                }
                resolve_upward(leaf.parent, &mut stats.pruned_branches);
            }
            encoded.clear();
        }

        for pair in stack.windows(2) {
            let parent = pair[0].borrow();
            let mut node = pair[1].borrow_mut();
            if node.pruned || node.resolved {
                continue;
            }
            node.alpha = node.alpha.max(parent.alpha);
            node.beta = node.beta.min(parent.beta);
            if parent.pruned || parent.resolved || node.alpha >= node.beta {
                node.prune(&mut stats.pruned_branches);
            }
        }
    }

    let mut root = root.borrow_mut();
    let (best_index, score) = root.best.expect("a nonempty root has a score");
    root.root_scores
        .sort_unstable_by(|&(left_index, left), &(right_index, right)| {
            let score_order = if maximizing {
                right.partial_cmp(&left)
            } else {
                left.partial_cmp(&right)
            };
            score_order
                .expect("validated finite score")
                .then(left_index.cmp(&right_index))
        });
    let candidates = root
        .root_scores
        .iter()
        .take(options.top_k)
        .map(|&(index, score)| {
            (
                SanPlus::from_move(board.position.clone(), root.moves[index]).to_string(),
                score,
            )
        })
        .collect();
    Ok((
        Move::from(root.moves[best_index]),
        score,
        candidates,
        stats.nodes_visited,
        stats.pruned_branches,
        stats.leaf_batches,
    ))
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
) -> PyResult<SearchOutput> {
    if depth == 0 || batch_size == 0 {
        return Err(PyValueError::new_err(
            "Search depth and batch size must be positive.",
        ));
    }
    let board_snapshot = (*board).clone();
    drop(board);
    let options = SearchOptions {
        depth,
        batch_size,
        top_k,
        gamma,
        claim_draw,
        win_reward,
    };
    py.detach(move || {
        run_search(board_snapshot, options, |encoded| {
            Python::attach(|py| {
                evaluator
                    .call1(py, (PyByteArray::new(py, encoded),))?
                    .extract(py)
            })
        })
    })
}
