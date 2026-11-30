import chess
import numpy as np
import torch

from utils import get_device


class ChessEnvironment:
    CLIP_THRESHOLD = 200
    DEFAULT_GAMMA: float = 0.99
    WIN_REWARD: float = 100.0
    INNER_CENTER_WEIGHT: float = 1.0
    OUTER_CENTER_WEIGHT: float = 0.5
    PIECE_VALUES: dict[chess.PieceType, float] = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.0,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,
    }
    INNER_CENTER_MASK: int = chess.BB_D4 | chess.BB_D5 | chess.BB_E4 | chess.BB_E5
    OUTER_CENTER_MASK: int = (
        chess.BB_C3
        | chess.BB_C4
        | chess.BB_C5
        | chess.BB_C6
        | chess.BB_D3
        | chess.BB_D6
        | chess.BB_E3
        | chess.BB_E6
        | chess.BB_F3
        | chess.BB_F4
        | chess.BB_F5
        | chess.BB_F6
    )

    @staticmethod
    def board_to_tensor(
        board: chess.Board,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """
        Encodes board state into a (17, 8, 8) tensor via early fusion:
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

        planes = np.zeros((17, 64), dtype=np.float32)

        for piece_type in range(1, 7):
            for sq in board.pieces(piece_type, chess.WHITE):
                planes[piece_type - 1, sq] = 1.0
            for sq in board.pieces(piece_type, chess.BLACK):
                planes[piece_type + 5, sq] = 1.0

        if board.turn == chess.WHITE:
            planes[12, :] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            planes[13, :] = 1.0
        if board.has_kingside_castling_rights(chess.WHITE):
            planes[14, :] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            planes[15, :] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            planes[16, :] = 1.0

        planes = np.reshape(planes, shape=(17, 8, 8))
        return torch.tensor(planes, device=device, dtype=dtype)

    def __init__(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        fen: str | None = chess.STARTING_FEN,
        gamma: float = DEFAULT_GAMMA,
    ):
        self.device = get_device() if device is None else torch.device(device)
        self.dtype = dtype
        self.board = chess.Board(fen=fen)
        self.steps = 0
        self.gamma = gamma

    def reset(self, fen: str | None = chess.STARTING_FEN) -> torch.Tensor:
        self.board.set_fen(fen) if fen else self.board.reset()
        self.steps = 0
        return self.get_state_tensor()

    def get_state_tensor(self) -> torch.Tensor:
        return ChessEnvironment.board_to_tensor(self.board, self.device, self.dtype)

    def get_legal_moves(self) -> list[chess.Move]:
        return list(self.board.legal_moves)

    @classmethod
    def center_potential(cls, board: chess.Board) -> float:
        """
        Computes White-centric center occupation potential Phi(s).
        Inner center (d4, d5, e4, e5): +/-1.0 per occupied square.
        Outer center (c3-c6, d3, d6, e3, e6, f3-f6): +/-0.5 per occupied square.
        """
        white_occ = board.occupied_co[chess.WHITE]
        black_occ = board.occupied_co[chess.BLACK]

        inner_diff = (white_occ & cls.INNER_CENTER_MASK).bit_count() - (
            black_occ & cls.INNER_CENTER_MASK
        ).bit_count()
        outer_diff = (white_occ & cls.OUTER_CENTER_MASK).bit_count() - (
            black_occ & cls.OUTER_CENTER_MASK
        ).bit_count()

        return inner_diff * cls.INNER_CENTER_WEIGHT + outer_diff * cls.OUTER_CENTER_WEIGHT

    @classmethod
    def capture_reward(cls, board: chess.Board, move: chess.Move) -> float:
        """
        Computes White-centric immediate capture reward for `move` BEFORE it is pushed.
        """
        if not board.is_capture(move):
            return 0.0

        if board.is_en_passant(move):
            captured_val = cls.PIECE_VALUES[chess.PAWN]
        else:
            captured_piece = board.piece_at(move.to_square)
            captured_val = cls.PIECE_VALUES[captured_piece.piece_type] if captured_piece is not None else 0.0

        return captured_val if board.turn == chess.WHITE else -captured_val

    @classmethod
    def compute_step_reward(
        cls,
        terminal_reward: float,
        capture_reward: float,
        phi_before: float,
        phi_after: float,
        gamma: float = DEFAULT_GAMMA,
    ) -> float:
        """
        Combines terminal outcome, capture reward, and potential-based center shaping
        into the White-centric single-step reward.
        """
        return terminal_reward + capture_reward + (gamma * phi_after - phi_before)

    def get_outcome(self, claim_draw: bool = True) -> tuple[bool, float]:
        """
        Checks terminal outcome from White's perspective (+100.0 White win, -100.0 Black win, 0.0 draw).
        Returns: (is_terminal, white_centric_value)
        """
        outcome = self.board.outcome(claim_draw=claim_draw)
        if outcome is not None:
            if outcome.winner == chess.WHITE:
                return True, self.WIN_REWARD
            elif outcome.winner == chess.BLACK:
                return True, -self.WIN_REWARD
            else:
                return True, 0.0
        return False, 0.0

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

        phi_before = self.center_potential(self.board)
        cap_r = self.capture_reward(self.board, move)

        self.board.push(move)
        self.steps += 1

        is_term, term_r = self.get_outcome(claim_draw=True)
        truncated = (self.steps >= self.CLIP_THRESHOLD) and not is_term
        phi_after = 0.0 if is_term else self.center_potential(self.board)

        white_reward = self.compute_step_reward(term_r, cap_r, phi_before, phi_after, self.gamma)
        reward = white_reward if player_side == chess.WHITE else -white_reward

        return self.get_state_tensor(), reward, is_term, truncated
