import torch
from torch import nn

from chess import chess
from agent.environment import ChessEnvironment
from agent.value_vit import ValueViT
from utils import get_device


class ValueIterationAgent:
    """
    Value Iteration Agent for Chess.
    Leverages the environment's known deterministic transition model to evaluate
    successor states directly via a learned ValueViT network with NoisyLinear exploration.

    Value semantics (White-Centric expected future return):
      +100.0: Guaranteed / Expected White victory
         0.0: Draw / Equal position
      -100.0: Guaranteed / Expected Black victory
    """

    DEFAULT_GAMMA: float = 0.99
    DEFAULT_EVAL_CHUNK_SIZE: int = 4096

    def __init__(
        self,
        model: nn.Module | None = None,
        device: torch.device | str | None = None,
        gamma: float = DEFAULT_GAMMA,
        eval_chunk_size: int = DEFAULT_EVAL_CHUNK_SIZE,
    ):
        self.device = get_device() if device is None else torch.device(device)
        self.gamma = gamma
        self.eval_chunk_size = eval_chunk_size
        if model is None:
            self.model = ValueViT().to(self.device)
        else:
            self.model = model.to(self.device)
        self.model.eval()

    @staticmethod
    def _expand_boards(
        boards: list[chess.Board],
        claim_draw: bool = False,
    ) -> tuple[
        list[list[chess.Move]],
        list[list[float]],
        list[list[int | None]],
        list[torch.Tensor],
        list[int],
    ]:
        """Expands all 1-ply legal moves across `boards` and collects non-terminal tensors."""
        all_moves: list[list[chess.Move]] = []
        term_rewards: list[list[float]] = []
        tensor_slots: list[list[int | None]] = []
        non_term_tensors: list[torch.Tensor] = []
        non_term_env_ids: list[int] = []

        for env_idx, board in enumerate(boards):
            moves = list(board.legal_moves)
            all_moves.append(moves)
            rewards: list[float] = []
            slots: list[int | None] = []

            for move in moves:
                board.push(move)
                is_term, term_r = ChessEnvironment.board_outcome(board, claim_draw=claim_draw)
                rewards.append(term_r)
                if is_term:
                    slots.append(None)
                else:
                    slots.append(len(non_term_tensors))
                    non_term_tensors.append(ChessEnvironment.board_to_tensor(board, device="cpu"))
                    non_term_env_ids.append(env_idx)
                board.pop()

            term_rewards.append(rewards)
            tensor_slots.append(slots)

        return all_moves, term_rewards, tensor_slots, non_term_tensors, non_term_env_ids

    def score_tensors(
        self,
        model: nn.Module,
        tensors: list[torch.Tensor] | torch.Tensor,
        env_ids: list[int] | None = None,
    ) -> list[float]:
        """Evaluates board tensors in bounded chunks without tracking gradients."""
        vals: list[float] = []
        with torch.no_grad():
            for start in range(0, len(tensors), self.eval_chunk_size):
                end = start + self.eval_chunk_size
                chunk = tensors[start:end]
                batch = chunk if isinstance(chunk, torch.Tensor) else torch.stack(chunk)
                batch = batch.to(self.device)
                if env_ids is not None and isinstance(model, ValueViT):
                    id_tensor = torch.tensor(env_ids[start:end], device=self.device, dtype=torch.long)
                    preds = model(batch, env_ids=id_tensor)
                else:
                    preds = model(batch)
                vals.extend(preds.squeeze(-1).float().cpu().tolist())
        return vals

    def evaluate_boards_batch(
        self,
        boards: list[chess.Board],
        use_batch_noise: bool = False,
        claim_draw: bool = False,
    ) -> list[tuple[list[chess.Move], torch.Tensor]]:
        """
        Batches 1-ply successor evaluations across `boards`, chunked by `self.eval_chunk_size`.
        """
        all_moves, term_rewards, tensor_slots, non_term_tensors, non_term_env_ids = (
            self._expand_boards(boards, claim_draw=claim_draw)
        )
        model_vals = (
            self.score_tensors(
                self.model,
                non_term_tensors,
                env_ids=non_term_env_ids if use_batch_noise else None,
            )
            if non_term_tensors
            else []
        )

        results: list[tuple[list[chess.Move], torch.Tensor]] = []
        for moves, rewards, slots in zip(all_moves, term_rewards, tensor_slots):
            if not moves:
                results.append((moves, torch.empty(0, device=self.device, dtype=torch.float32)))
                continue

            scores = [
                r if slot is None else (r + self.gamma * model_vals[slot])
                for r, slot in zip(rewards, slots)
            ]
            results.append((moves, torch.tensor(scores, device=self.device, dtype=torch.float32)))

        return results

    def select_actions_batch(
        self,
        envs: list[ChessEnvironment],
    ) -> list[chess.Move]:
        """
        Selects legal moves for a batch of environments concurrently using 1-ply Bellman backup:
          - White maximizes r(s, a, s') + gamma * V(s')
          - Black minimizes r(s, a, s') + gamma * V(s')
        Exploration is handled entirely via parameter noise in NoisyLinear.
        """
        if isinstance(self.model, ValueViT):
            self.model.reset_noise(num_envs=len(envs))
        successors_batch = self.evaluate_boards_batch(
            [env.board for env in envs],
            use_batch_noise=True,
            claim_draw=False,
        )
        selected_moves: list[chess.Move] = []

        for env, (moves, values) in zip(envs, successors_batch):
            if not moves:
                raise ValueError("No legal moves available in the current environment state.")

            is_white = env.board.turn == chess.WHITE
            best_idx = int(torch.argmax(values).item()) if is_white else int(torch.argmin(values).item())
            selected_moves.append(moves[best_idx])

        return selected_moves
