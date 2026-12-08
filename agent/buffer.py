import collections
import random

import torch


class StepNode:
    """Single self-play transition node chained to the next ply of the same game."""

    __slots__ = ("state", "fen", "reward", "terminated", "next_fen", "next")

    def __init__(
        self,
        state: torch.Tensor,
        fen: str,
        reward: float,
        terminated: bool,
        next_fen: str | None = None,
    ):
        self.state = state
        self.fen = fen
        self.reward = reward
        self.terminated = terminated
        self.next_fen = next_fen
        self.next: StepNode | None = None


class ReplayBuffer:
    """Linked-node replay buffer supporting n-step Double Value Iteration sampling."""

    def __init__(self, capacity: int, num_envs: int, n_step: int = 4, gamma: float = 0.99):
        if n_step < 1:
            raise ValueError(f"n_step must be >= 1, got {n_step}")
        self.n_step = n_step
        self.gamma = gamma
        self._storage: collections.deque[StepNode] = collections.deque(maxlen=capacity)
        self._last: list[StepNode | None] = [None] * num_envs

    def __len__(self) -> int:
        return len(self._storage)

    def push(
        self,
        env_idx: int,
        pre_state: torch.Tensor,
        pre_fen: str,
        reward: float,
        next_fen: str,
        terminated: bool,
        truncated: bool,
    ) -> None:
        node = StepNode(
            state=pre_state,
            fen=pre_fen,
            reward=reward,
            terminated=terminated,
            next_fen=next_fen if truncated else None,
        )
        prev = self._last[env_idx]
        if prev is not None:
            prev.next = node
        self._storage.append(node)
        self._last[env_idx] = None if (terminated or truncated) else node

    def _resolve_n_step(self, start: StepNode) -> tuple[float, str | None, float]:
        ret = 0.0
        discount = 1.0
        curr = start

        for _ in range(self.n_step - 1):
            if curr.terminated:
                ret += discount * curr.reward
                return ret, None, 0.0
            if curr.next_fen is not None:
                ret += discount * curr.reward
                return ret, curr.next_fen, discount * self.gamma
            if curr.next is None:
                return ret, curr.fen, discount

            ret += discount * curr.reward
            discount *= self.gamma
            curr = curr.next

        return ret, curr.fen, discount

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
        nodes = random.sample(self._storage, batch_size)
        states = torch.stack([node.state for node in nodes]).to(device)

        returns: list[float] = []
        boot_fens: list[str] = []
        boot_indices: list[int] = []
        boot_gammas: list[float] = []

        for idx, node in enumerate(nodes):
            ret, boot_fen, boot_gamma = self._resolve_n_step(node)
            returns.append(ret)
            if boot_fen is not None and boot_gamma != 0.0:
                boot_fens.append(boot_fen)
                boot_indices.append(idx)
                boot_gammas.append(boot_gamma)

        targets = torch.tensor(returns, device=device, dtype=torch.float32).unsqueeze(-1)
        boot_idx = torch.tensor(boot_indices, device=device, dtype=torch.long)
        boot_gamma_t = torch.tensor(boot_gammas, device=device, dtype=torch.float32).unsqueeze(-1)
        return states, targets, boot_fens, boot_idx, boot_gamma_t
