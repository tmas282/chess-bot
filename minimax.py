from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import chess
import torch

from agent.environment import ChessEnvironment
from agent.value_agent import ValueIterationAgent
from agent.value_vit import ValueViT


@dataclass(frozen=True)
class SearchResult:
    """Result and telemetry returned by MinimaxSearch.search()."""

    best_move: chess.Move
    score: float
    depth: int
    top_candidates: list[tuple[str, float]]
    nodes_visited: int
    pruned_branches: int
    leaf_batches: int
    elapsed_sec: float


@dataclass(slots=True)
class _SearchNode:
    """Explicit DFS tree node for batch-deferred alpha-beta minimax."""

    parent: _SearchNode | None
    move_from_parent: chess.Move | None
    move_idx_in_parent: int
    maximizing: bool
    depth: int
    ply: int
    moves: list[chess.Move]
    alpha: float
    beta: float
    next_move_idx: int = 0
    best_value: float = field(init=False)
    best_move: chess.Move | None = None
    best_move_idx: int = -1
    has_value: bool = False
    pending_children: int = 0
    pruned: bool = False
    resolved: bool = False
    root_move_scores: dict[chess.Move, float] | None = field(init=False)

    def __post_init__(self) -> None:
        self.best_value = -math.inf if self.maximizing else math.inf
        self.root_move_scores = {} if self.parent is None else None


class MinimaxSearch:
    """
    Batch-deferred Minimax tree search with Alpha-Beta pruning on top of ValueIterationAgent.

    Walks depth-first down to depth == 0, collecting unevaluated non-terminal leaf states
    into batches of up to `batch_size` for vectorized evaluation via `agent.score_tensors`,
    then backpropagates scores, updates alpha/beta bounds, and prunes when alpha >= beta.
    """

    DEFAULT_DEPTH: int = 4
    DEFAULT_BATCH_SIZE: int = 512

    def __init__(
        self,
        agent: ValueIterationAgent,
        depth: int = DEFAULT_DEPTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        claim_draw: bool = True,
        gamma: float | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        resolved_gamma = agent.gamma if gamma is None else gamma
        if not (0.0 < resolved_gamma <= 1.0):
            raise ValueError(f"gamma must be in (0.0, 1.0], got {resolved_gamma}")

        self.agent = agent
        self.depth = depth
        self.batch_size = batch_size
        self.claim_draw = claim_draw
        self.gamma = resolved_gamma

    @staticmethod
    def _terminal_outcome(board: chess.Board, claim_draw: bool) -> tuple[bool, float]:
        """Fast terminal check avoiding python-chess's costly can_claim_threefold_repetition()."""
        is_term, term_r = ChessEnvironment.board_outcome(board, claim_draw=False)
        if is_term:
            return True, term_r
        if claim_draw and (
            board.halfmove_clock >= 100 or (board.halfmove_clock >= 8 and board.is_repetition(3))
        ):
            return True, 0.0
        return False, 0.0

    def select_move(self, board: chess.Board, depth: int | None = None) -> chess.Move:
        """Selects the optimal move for `board` using alpha-beta minimax search."""
        return self.search(board, depth=depth).best_move

    def search(self, board: chess.Board, depth: int | None = None, top_k: int = 3) -> SearchResult:
        """Searches `board` up to `depth` plies without mutating `board`."""
        search_depth = self.depth if depth is None else depth
        if search_depth < 1:
            raise ValueError(f"depth must be >= 1, got {search_depth}")

        work_board = board.copy(stack=True)
        root_moves = list(work_board.legal_moves)
        if not root_moves:
            raise ValueError("No legal moves available in the current position.")

        start_time = time.perf_counter()
        gamma_powers = [self.gamma ** p for p in range(search_depth + 1)]
        nodes_visited = pruned_branches = leaf_batches = 0

        root = _SearchNode(
            parent=None,
            move_from_parent=None,
            move_idx_in_parent=-1,
            maximizing=(work_board.turn == chess.WHITE),
            depth=search_depth,
            ply=0,
            moves=root_moves,
            alpha=-math.inf,
            beta=math.inf,
        )

        def prune_node(node: _SearchNode) -> None:
            nonlocal pruned_branches
            remaining = len(node.moves) - node.next_move_idx
            if remaining > 0:
                pruned_branches += remaining
                node.next_move_idx = len(node.moves)
            node.pruned = True

        def apply_child_value(node: _SearchNode, move: chess.Move, move_idx: int, val: float) -> None:
            if node.resolved:
                return
            if node.root_move_scores is not None:
                node.root_move_scores[move] = val

            is_better = (
                not node.has_value
                or (val > node.best_value if node.maximizing else val < node.best_value)
                or (val == node.best_value and move_idx < node.best_move_idx)
            )
            if is_better:
                node.has_value = True
                node.best_value = val
                node.best_move = move
                node.best_move_idx = move_idx

            if node.maximizing:
                node.alpha = max(node.alpha, node.best_value)
            else:
                node.beta = min(node.beta, node.best_value)

            if not node.pruned and node.alpha >= node.beta:
                prune_node(node)

        def try_resolve_upward(node: _SearchNode | None) -> None:
            while (
                node is not None
                and not node.resolved
                and node.pending_children == 0
                and (node.pruned or node.next_move_idx >= len(node.moves))
            ):
                if node.pruned:
                    prune_node(node)
                node.resolved = True
                parent = node.parent
                if parent is None:
                    break
                parent.pending_children -= 1
                if node.has_value and not parent.pruned:
                    assert node.move_from_parent is not None
                    apply_child_value(parent, node.move_from_parent, node.move_idx_in_parent, node.best_value)
                node = parent

        was_training = self.agent.model.training
        vit_model = self.agent.model if isinstance(self.agent.model, ValueViT) else None
        was_noisy = vit_model.mlp_value_func.use_noise if vit_model is not None else False

        try:
            self.agent.model.eval()
            if vit_model is not None:
                vit_model.set_noise(False)

            stack: list[_SearchNode] = [root]
            pending_leaves: list[tuple[_SearchNode, chess.Move, int, int, torch.Tensor]] = []

            while stack or pending_leaves:
                # 1. Depth-first traversal collecting up to `batch_size` leaf states
                while stack and len(pending_leaves) < self.batch_size:
                    node = stack[-1]
                    if node.resolved or node.pruned or node.next_move_idx >= len(node.moves):
                        stack.pop()
                        if node.parent is not None:
                            work_board.pop()
                        if not node.resolved:
                            try_resolve_upward(node)
                        continue

                    move_idx = node.next_move_idx
                    move = node.moves[move_idx]
                    node.next_move_idx += 1
                    work_board.push(move)
                    nodes_visited += 1

                    is_term, term_r = self._terminal_outcome(work_board, self.claim_draw)
                    if is_term:
                        work_board.pop()
                        apply_child_value(node, move, move_idx, gamma_powers[node.ply] * term_r)
                    elif node.depth == 1:
                        tensor = ChessEnvironment.board_to_tensor(work_board, device="cpu")
                        work_board.pop()
                        node.pending_children += 1
                        pending_leaves.append((node, move, move_idx, node.ply + 1, tensor))
                    else:
                        child = _SearchNode(
                            parent=node,
                            move_from_parent=move,
                            move_idx_in_parent=move_idx,
                            maximizing=not node.maximizing,
                            depth=node.depth - 1,
                            ply=node.ply + 1,
                            moves=list(work_board.legal_moves),
                            alpha=node.alpha,
                            beta=node.beta,
                        )
                        node.pending_children += 1
                        stack.append(child)

                # 2. Evaluate collected leaf batch and backpropagate bounds up the tree
                if pending_leaves:
                    raw_vals = self.agent.score_tensors(self.agent.model, [item[4] for item in pending_leaves])
                    leaf_batches += 1
                    for (parent_node, move, move_idx, leaf_ply, _), raw_v in zip(pending_leaves, raw_vals):
                        parent_node.pending_children -= 1
                        if not parent_node.resolved and not parent_node.pruned:
                            apply_child_value(parent_node, move, move_idx, gamma_powers[leaf_ply] * raw_v)
                        try_resolve_upward(parent_node)
                    pending_leaves.clear()

                # 3. Propagate tightened alpha/beta bounds down the remaining DFS stack
                for idx in range(1, len(stack)):
                    parent, child = stack[idx - 1], stack[idx]
                    if child.resolved or child.pruned:
                        continue
                    if parent.pruned or parent.resolved:
                        prune_node(child)
                    else:
                        child.alpha = max(child.alpha, parent.alpha)
                        child.beta = min(child.beta, parent.beta)
                        if child.alpha >= child.beta:
                            prune_node(child)
        finally:
            if vit_model is not None:
                vit_model.set_noise(was_noisy)
            self.agent.model.train(was_training)

        assert root.best_move is not None and root.root_move_scores is not None
        other_moves = [(m, sc) for m, sc in root.root_move_scores.items() if m != root.best_move]
        other_moves.sort(key=lambda item: item[1], reverse=(board.turn == chess.WHITE))
        top_candidates = [
            (board.san(m), sc)
            for m, sc in [(root.best_move, root.best_value), *other_moves][: max(0, top_k)]
        ]

        return SearchResult(
            best_move=root.best_move,
            score=root.best_value,
            depth=search_depth,
            top_candidates=top_candidates,
            nodes_visited=nodes_visited,
            pruned_branches=pruned_branches,
            leaf_batches=leaf_batches,
            elapsed_sec=time.perf_counter() - start_time,
        )
