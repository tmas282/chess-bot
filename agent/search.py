import time
from dataclasses import dataclass

import torch

from chess import chess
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


class MinimaxSearch:
    """Run alpha-beta minimax in Rust with batched PyTorch leaf evaluation."""

    DEFAULT_DEPTH: int = 4
    DEFAULT_BATCH_SIZE: int = 32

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
        self.win_reward = ChessEnvironment.WIN_REWARD
        self.gamma = resolved_gamma

    def select_move(self, board: chess.Board, depth: int | None = None) -> chess.Move:
        """Selects the optimal move for `board` using alpha-beta minimax search."""
        return self.search(board, depth=depth).best_move

    def search(self, board: chess.Board, depth: int | None = None, top_k: int = 3) -> SearchResult:
        """Searches `board` up to `depth` plies without mutating `board`."""
        search_depth = self.depth if depth is None else depth
        if search_depth < 1:
            raise ValueError(f"depth must be >= 1, got {search_depth}")

        start_time = time.perf_counter()
        model = self.agent.model
        was_training = model.training
        vit_model = model if isinstance(model, ValueViT) else None
        was_noisy = vit_model.mlp_value_func.use_noise if vit_model is not None else False

        def evaluate(encoded: bytearray) -> list[float]:
            batch = torch.frombuffer(encoded, dtype=torch.uint8).reshape(-1, 17, 8, 8)
            return self.agent.score_tensors(model, batch)

        try:
            model.eval()
            if vit_model is not None:
                vit_model.set_noise(False)
            move, score, candidates, nodes, pruned, batches = chess.search(
                board,
                evaluate,
                depth=search_depth,
                batch_size=self.batch_size,
                top_k=max(0, top_k),
                gamma=self.gamma,
                claim_draw=self.claim_draw,
                win_reward=self.win_reward,
            )
        finally:
            if vit_model is not None:
                vit_model.set_noise(was_noisy)
            model.train(was_training)

        return SearchResult(
            best_move=move,
            score=score,
            depth=search_depth,
            top_candidates=candidates,
            nodes_visited=nodes,
            pruned_branches=pruned,
            leaf_batches=batches,
            elapsed_sec=time.perf_counter() - start_time,
        )
