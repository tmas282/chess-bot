import chess
import torch
from torch import nn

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

    def reset_noise(self, num_envs: int | None = None):
        if hasattr(self.model, "reset_noise") and isinstance(self.model, ValueViT):
            self.model.reset_noise(num_envs=num_envs)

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

    def _score_tensors(
        self,
        model: nn.Module,
        tensors: list[torch.Tensor],
        env_ids: list[int] | None = None,
    ) -> list[float]:
        """Evaluates board tensors in bounded chunks without tracking gradients."""
        vals: list[float] = []
        with torch.no_grad():
            for start in range(0, len(tensors), self.eval_chunk_size):
                end = start + self.eval_chunk_size
                batch = torch.stack(tensors[start:end]).to(self.device)
                if env_ids is not None and isinstance(model, ValueViT):
                    id_tensor = torch.tensor(env_ids[start:end], device=self.device, dtype=torch.long)
                    preds = model(batch, env_ids=id_tensor)
                else:
                    preds = model(batch)
                vals.extend(preds.squeeze(-1).float().cpu().tolist())
        return vals

    @torch.inference_mode()
    def evaluate_state(self, env: ChessEnvironment) -> float:
        """
        Evaluates the current state of the environment, returning its White-centric expected future return.
        Terminal states have 0.0 future return (terminal reward is received upon transitioning into them).
        """
        is_term, _ = env.get_outcome(claim_draw=True)
        if is_term:
            return 0.0

        tensor = env.get_state_tensor().to(self.device).unsqueeze(0)
        value = self.model(tensor).item()
        return float(value)

    @torch.inference_mode()
    def evaluate_successors(
        self,
        env: ChessEnvironment,
    ) -> tuple[list[chess.Move], torch.Tensor]:
        """
        Computes all legal moves and their deterministic successor state values for an environment.
        """
        return self.evaluate_successors_batch([env])[0]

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
            self._score_tensors(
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

    @torch.inference_mode()
    def evaluate_successors_batch(
        self,
        envs: list[ChessEnvironment],
        use_batch_noise: bool = False,
    ) -> list[tuple[list[chess.Move], torch.Tensor]]:
        """
        Batches successor evaluations across multiple environments (e.g., parallel self-play games).
        """
        return self.evaluate_boards_batch(
            [env.board for env in envs],
            use_batch_noise=use_batch_noise,
            claim_draw=False,
        )

    def compute_double_targets(
        self,
        fens: list[str],
        target_model: nn.Module,
    ) -> torch.Tensor:
        """
        Computes 1-step Double Value Iteration TD targets:
          - Online `self.model` selects greedy 1-ply action a* (with noise temporarily disabled).
          - Frozen `target_model` evaluates the selected successor s* = T(s, a*).
        """
        boards = [chess.Board(fen) for fen in fens]
        all_moves, term_rewards, tensor_slots, non_term_tensors, _ = self._expand_boards(
            boards, claim_draw=False
        )

        online_vals: list[float] = []
        if non_term_tensors:
            was_training = self.model.training
            vit_model = self.model if isinstance(self.model, ValueViT) else None
            was_noisy = vit_model.mlp_value_func.use_noise if vit_model is not None else False
            try:
                self.model.eval()
                if vit_model is not None:
                    vit_model.set_noise(False)
                online_vals = self._score_tensors(self.model, non_term_tensors)
            finally:
                if vit_model is not None:
                    vit_model.set_noise(was_noisy)
                self.model.train(was_training)

        targets = torch.zeros((len(fens), 1), device=self.device, dtype=torch.float32)
        selected_tensors: list[torch.Tensor] = []
        selected_board_indices: list[int] = []

        for b_idx, (board, moves, rewards, slots) in enumerate(
            zip(boards, all_moves, term_rewards, tensor_slots)
        ):
            if not moves:
                _, term_r = ChessEnvironment.board_outcome(board, claim_draw=False)
                targets[b_idx, 0] = term_r
                continue

            scores = [
                r if slot is None else (r + self.gamma * online_vals[slot])
                for r, slot in zip(rewards, slots)
            ]
            is_white = board.turn == chess.WHITE
            best_m = (
                max(range(len(scores)), key=scores.__getitem__)
                if is_white
                else min(range(len(scores)), key=scores.__getitem__)
            )
            best_slot = slots[best_m]
            if best_slot is None:
                targets[b_idx, 0] = rewards[best_m]
            else:
                selected_tensors.append(non_term_tensors[best_slot])
                selected_board_indices.append(b_idx)

        if selected_tensors:
            target_vals = self._score_tensors(target_model, selected_tensors)
            for b_idx, t_val in zip(selected_board_indices, target_vals):
                targets[b_idx, 0] = self.gamma * t_val

        return targets

    def select_action(
        self,
        env: ChessEnvironment,
    ) -> chess.Move:
        """
        Selects a legal move for a single environment.
        """
        return self.select_actions_batch([env])[0]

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
        self.reset_noise(len(envs))
        successors_batch = self.evaluate_successors_batch(envs, use_batch_noise=True)
        selected_moves: list[chess.Move] = []

        for env, (moves, values) in zip(envs, successors_batch):
            if not moves:
                raise ValueError("No legal moves available in the current environment state.")

            is_white = env.board.turn == chess.WHITE
            best_idx = int(torch.argmax(values).item()) if is_white else int(torch.argmin(values).item())
            selected_moves.append(moves[best_idx])

        return selected_moves
