import random

import torch

from chess import chess
from utils import get_device


class ChessEnvironment:
    CLIP_THRESHOLD = 200
    WIN_REWARD: float = 1.0

    @staticmethod
    def board_to_tensor(
        board: chess.Board | str,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        """
        Encodes a board or FEN into a (17, 8, 8) tensor via early fusion:
          - Planes 0-5:   White pieces (P, N, B, R, Q, K)
          - Planes 6-11:  Black pieces (P, N, B, R, Q, K)
          - Plane 12:     Turn (1.0 for White, 0.0 for Black)
          - Plane 13:     White Queenside castling rights (1.0 or 0.0)
          - Plane 14:     White Kingside castling rights (1.0 or 0.0)
          - Plane 15:     Black Queenside castling rights (1.0 or 0.0)
          - Plane 16:     Black Kingside castling rights (1.0 or 0.0)
        """
        if device is None:
            device = get_device()

        encoded = chess.encode_fen(board) if isinstance(board, str) else board.encode()
        planes = torch.frombuffer(encoded, dtype=torch.uint8).reshape(17, 8, 8)
        return planes.to(device=device, dtype=dtype)

    def __init__(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
        fen: str | None = None,
        max_opening_plies: int = 0,
    ):
        self.device = get_device() if device is None else torch.device(device)
        self.dtype = dtype
        if max_opening_plies == 1:
            raise ValueError("max_opening_plies must be at least 2 when openings are enabled")
        self.max_opening_plies = max(0, max_opening_plies)
        self.board = chess.Board()
        self.steps = 0
        self.reset(fen=fen)

    def _randomize_opening(self) -> None:
        """Plays 2..max_opening_plies random legal moves from the starting position."""
        for _ in range(random.randint(2, self.max_opening_plies)):
            legal_moves = list(self.board.legal_moves)
            if not legal_moves:
                break
            self.board.push(random.choice(legal_moves))
            if self.board.outcome(claim_draw=False) is not None:
                self.board.pop()
                break

    def reset(self, fen: str | None = None) -> torch.Tensor:
        self._play_english = False
        self._play_black_defense = False
        if fen is not None:
            self.board.set_fen(fen)
        else:
            self.board.reset()
            if self.max_opening_plies >= 2:
                opening = random.choice(("random", "agent", "english"))
                if opening == "random":
                    self._randomize_opening()
                else:
                    self._play_english = opening == "english"
                    # The other third of games already starts with a random reply.
                    self._play_black_defense = random.choice((False, True))
        self.steps = 0
        return self.get_state_tensor()

    def get_opening_move(self) -> chess.Move | None:
        """Returns a scripted move for this turn, if the game follows the opening."""
        if self._play_english and self.steps == 0:
            move_uci = "c2c4"
        elif self._play_black_defense and self.steps == 1:
            first_move = self.board.move_stack[0].uci()
            move_uci = "d7d6" if first_move == "e2e4" else "g8f6"
        else:
            return None

        move = chess.Move.from_uci(move_uci)
        return move if self.board.is_legal(move) else None

    def get_state_tensor(self) -> torch.Tensor:
        return ChessEnvironment.board_to_tensor(self.board, self.device, self.dtype)

    def get_legal_moves(self) -> list[chess.Move]:
        return list(self.board.legal_moves)

    @classmethod
    def board_outcome(cls, board: chess.Board, claim_draw: bool = True) -> tuple[bool, float]:
        """
        Checks terminal outcome of `board` from White's perspective (+1.0 White win, -1.0 Black win, 0.0 draw).
        Returns: (is_terminal, white_centric_value)
        """
        outcome = board.outcome(claim_draw=claim_draw)
        if outcome is not None:
            if outcome.winner == chess.WHITE:
                return True, cls.WIN_REWARD
            if outcome.winner == chess.BLACK:
                return True, -cls.WIN_REWARD
            return True, 0.0
        return False, 0.0

    def get_outcome(self, claim_draw: bool = True) -> tuple[bool, float]:
        """
        Checks terminal outcome from White's perspective (+1.0 White win, -1.0 Black win, 0.0 draw).
        Returns: (is_terminal, white_centric_value)
        """
        return self.board_outcome(self.board, claim_draw=claim_draw)

    def step(
        self,
        move: chess.Move,
        player_side: chess.Color = chess.WHITE,
    ) -> tuple[torch.Tensor, float, bool, bool]:
        """
        Applies a legal chess.Move to the environment.
        Returns: (next_state_tensor, reward, terminated, truncated)
        """
        if not self.board.is_legal(move):
            penalty = -self.WIN_REWARD if self.board.turn == player_side else self.WIN_REWARD
            return self.get_state_tensor(), penalty, True, False

        self.board.push(move)
        self.steps += 1

        is_term, term_r = self.get_outcome(claim_draw=True)
        truncated = (self.steps >= self.CLIP_THRESHOLD) and not is_term
        reward = term_r if player_side == chess.WHITE else -term_r

        return self.get_state_tensor(), reward, is_term, truncated
