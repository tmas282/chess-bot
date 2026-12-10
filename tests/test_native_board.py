import unittest

import torch

import play
from chess import chess
from agent.environment import ChessEnvironment


class TestNativeBoard(unittest.TestCase):
    def test_move_counts_match_standard_perft_positions(self):
        def perft(board, depth):
            if depth == 1:
                return len(board.legal_moves)
            nodes = 0
            for move in board.legal_moves:
                board.push(move)
                nodes += perft(board, depth - 1)
                board.pop()
            return nodes

        positions = [
            (chess.STARTING_FEN, 3, 8902),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, 2812),
        ]
        for fen, depth, expected in positions:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                self.assertEqual(perft(board, depth), expected)
                self.assertEqual(board.fen(), fen)
                self.assertEqual(board.move_stack, [])

    def test_special_moves_keep_notation_and_history(self):
        positions = [
            ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", "O-O-O", "e1c1"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "exd6", "e5d6"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=N", "a7a8n"),
        ]
        for fen, san, uci in positions:
            with self.subTest(san=san):
                board = chess.Board(fen)
                move = board.parse_san(san)
                self.assertEqual(move, chess.Move.from_uci(uci))
                self.assertEqual(board.san(move), san)
                board.push(move)
                snapshot = board.copy(stack=True)
                self.assertEqual(snapshot.pop(), move)
                self.assertEqual(snapshot.fen(), fen)
                self.assertEqual(board.move_stack, [move])
                self.assertEqual(board.copy(stack=False).move_stack, [])

    def test_claimable_draws_with_a_next_move(self):
        board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"):
            board.push_san(san)
        self.assertFalse(board.is_repetition())
        self.assertIsNone(board.outcome())
        outcome = board.outcome(claim_draw=True)
        assert outcome is not None, "Expected a claimable threefold repetition draw"
        self.assertEqual(outcome.reason, "Threefold Repetition")
        for _ in range(2):
            for san in ("Ng8", "Nf3", "Nf6", "Ng1"):
                board.push_san(san)
        self.assertIsNone(board.outcome())
        board.push_san("Ng8")
        outcome = board.outcome()
        assert outcome is not None, "Expected an automatic fivefold repetition draw"
        self.assertEqual(outcome.reason, "Fivefold Repetition")

        board = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 99 60")
        self.assertIsNone(board.outcome())
        outcome = board.outcome(claim_draw=True)
        assert outcome is not None, "Expected a claimable fifty-move draw"
        self.assertEqual(outcome.reason, "Fifty Moves")

    def test_board_encoding_matches_checkpoint_input(self):
        board = chess.Board("r3k3/8/8/3pP3/8/8/8/4K2R b Kq - 0 1")
        expected = torch.zeros((17, 8, 8), dtype=torch.uint8)
        expected[0, 4, 4] = 1  # White pawn at e5
        expected[3, 0, 7] = 1
        expected[5, 0, 4] = 1
        expected[6, 4, 3] = 1  # Black pawn at d5
        expected[9, 7, 0] = 1
        expected[11, 7, 4] = 1
        expected[14].fill_(1)
        expected[15].fill_(1)
        torch.testing.assert_close(ChessEnvironment.board_to_tensor(board, device="cpu"), expected)
        torch.testing.assert_close(ChessEnvironment.board_to_tensor(board.fen(), device="cpu"), expected)

    def test_training_can_encode_fen_without_legal_game_history(self):
        fen = "4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1"
        tensor = ChessEnvironment.board_to_tensor(fen, device="cpu")
        self.assertEqual(tensor[0].sum().item(), 9)

    def test_pgn_from_black_to_move_position(self):
        fen = "4k2r/8/8/8/8/8/8/4K3 b k - 0 12"
        board = chess.Board(fen)
        moves = [board.push_san("O-O"), board.push_san("Kd2")]
        pgn = play.make_pgn_game(fen, moves, "Human", "Bot", "*", "Interrupted", 1)
        self.assertIn(f'[FEN "{fen}"]', pgn)
        self.assertIn('[SetUp "1"]', pgn)
        self.assertTrue(pgn.endswith("\n\n12... O-O 13. Kd2 *"))
