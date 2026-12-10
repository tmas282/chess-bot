"""Standard chess board and move types backed by the Rust extension."""

from ._native import Board, Move, Outcome, Piece, encode_fen, search

__all__ = [
    "Board", "Move", "Outcome", "Piece", "Color", "WHITE", "BLACK", "STARTING_FEN",
    "PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING", "square", "encode_fen", "search",
]

Color = bool
WHITE = True
BLACK = False
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = range(1, 7)
STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def square(file_index: int, rank_index: int) -> int:
    return rank_index * 8 + file_index
