import unittest
from unittest.mock import patch

import torch
from torch import nn

import play
from chess import chess
from agent.environment import ChessEnvironment
from agent.search import MinimaxSearch
from agent.value_agent import ValueIterationAgent
from agent.value_vit import ValueViT


class MaterialMockModel(nn.Module):
    """Fast deterministic White-centric evaluator derived from the (B, 17, 8, 8) tensor."""

    piece_weights: torch.Tensor
    center_bonus: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        piece_weights = torch.tensor([1.0, 3.0, 3.2, 5.0, 9.0, 0.0], dtype=torch.float32)
        self.register_buffer("piece_weights", piece_weights)
        # Subtle square preference (center squares slightly higher) so quiet moves vary in value
        sq = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        file_dist = torch.abs((sq % 8) - 3.5)
        rank_dist = torch.abs((sq // 8) - 3.5)
        center_bonus = 0.05 * (7.0 - file_dist - rank_dist)
        self.register_buffer("center_bonus", center_bonus)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        white_mat = (xf[:, 0:5].sum(dim=(2, 3)) * self.piece_weights[:5]).sum(dim=1)
        black_mat = (xf[:, 6:11].sum(dim=(2, 3)) * self.piece_weights[:5]).sum(dim=1)
        white_pos = (xf[:, 0:6].sum(dim=1) * self.center_bonus).sum(dim=(1, 2))
        black_pos = (xf[:, 6:12].sum(dim=1) * self.center_bonus).sum(dim=(1, 2))
        turn_nudge = 0.02 * (xf[:, 12, 0, 0] * 2.0 - 1.0)
        return (white_mat - black_mat + white_pos - black_pos + turn_nudge).unsqueeze(-1)


class ConstantMockModel(nn.Module):
    """Returns a fixed scalar value for every non-terminal position."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = float(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.size(0), 1), self.value, dtype=torch.float32, device=x.device)


def reference_bruteforce_minimax(
    board: chess.Board,
    agent: ValueIterationAgent,
    depth: int,
    gamma: float,
    claim_draw: bool = True,
) -> tuple[chess.Move, float, int]:
    """
    Pure unpruned recursive reference minimax with root-scale gamma discounting.
    Returns (best_move, root_score, nodes_visited).
    """
    nodes = 0

    def rec(b: chess.Board, d: int, ply: int) -> tuple[chess.Move | None, float]:
        nonlocal nodes
        moves = list(b.legal_moves)
        maximizing = b.turn == chess.WHITE
        best_move: chess.Move | None = None
        best_val = float("-inf") if maximizing else float("inf")

        for move in moves:
            b.push(move)
            nodes += 1
            is_term, term_r = ChessEnvironment.board_outcome(b, claim_draw=claim_draw)
            if is_term:
                val = (gamma ** ply) * term_r
            elif d == 1:
                t = ChessEnvironment.board_to_tensor(b, device="cpu")
                raw = agent.score_tensors(agent.model, [t])[0]
                val = (gamma ** (ply + 1)) * raw
            else:
                _, val = rec(b, d - 1, ply + 1)
            b.pop()

            if best_move is None or (maximizing and val > best_val) or (not maximizing and val < best_val):
                best_val = val
                best_move = move

        return best_move, best_val

    work = board.copy(stack=True)
    best_move, best_val = rec(work, depth, 0)
    assert best_move is not None
    return best_move, best_val, nodes


class TestMinimaxSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.model = MaterialMockModel()
        self.agent = ValueIterationAgent(model=self.model, device="cpu", gamma=0.99)

    def test_exact_equivalence_vs_bruteforce_minimax(self) -> None:
        # Tactical endgame/middlegame FENs (White and Black to move) with modest branching for fast brute force
        fens = [
            "4k3/8/8/3q4/4P3/8/4R3/4K3 w - - 0 1",
            "r3k3/8/8/3n4/4Q3/8/8/4K3 b - - 0 1",
            "6k1/5ppp/8/8/3B4/8/5PPP/4R1K1 w - - 0 1",
            "3qk3/8/8/4N3/8/8/4Q3/4K3 b - - 0 1",
        ]
        for fen in fens:
            board = chess.Board(fen)
            for depth in (1, 2, 3):
                ref_move, ref_score, _ = reference_bruteforce_minimax(
                    board, self.agent, depth=depth, gamma=self.agent.gamma
                )
                for batch_size in (1, 16, 512):
                    searcher = MinimaxSearch(self.agent, depth=depth, batch_size=batch_size)
                    res = searcher.search(board)
                    self.assertEqual(
                        res.best_move,
                        ref_move,
                        f"Move mismatch on {fen} depth={depth} batch_size={batch_size}",
                    )
                    self.assertAlmostEqual(
                        res.score,
                        ref_score,
                        places=4,
                        msg=f"Score mismatch on {fen} depth={depth} batch_size={batch_size}",
                    )
                    self.assertEqual(res.depth, depth)
                    self.assertEqual(res.top_candidates[0][0], board.san(res.best_move))

    def test_batch_size_invariance_on_opening_positions(self) -> None:
        fens = [
            chess.STARTING_FEN,
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        ]
        for fen in fens:
            board = chess.Board(fen)
            for depth in (1, 2):
                baseline = MinimaxSearch(self.agent, depth=depth, batch_size=1).search(board)
                for batch_size in (4, 32, 512):
                    res = MinimaxSearch(self.agent, depth=depth, batch_size=batch_size).search(board)
                    self.assertEqual(res.best_move, baseline.best_move)
                    self.assertAlmostEqual(res.score, baseline.score, places=4)

    def test_depth1_matches_value_iteration_agent(self) -> None:
        fens = [
            chess.STARTING_FEN,
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",
        ]
        searcher = MinimaxSearch(self.agent, depth=1, batch_size=512, claim_draw=True)
        for fen in fens:
            board = chess.Board(fen)
            moves, scores_tensor = self.agent.evaluate_boards_batch([board], claim_draw=True)[0]
            scores = scores_tensor.tolist()
            best_idx = (
                max(range(len(moves)), key=scores.__getitem__)
                if board.turn == chess.WHITE
                else min(range(len(moves)), key=scores.__getitem__)
            )
            res = searcher.search(board)
            self.assertEqual(res.best_move, moves[best_idx])
            self.assertAlmostEqual(res.score, scores[best_idx], places=4)

    def test_forced_mate_in_1_white_and_black(self) -> None:
        # Adversarial constant heuristic strongly favors Black (-80) on all non-terminal boards
        adv_agent = ValueIterationAgent(model=ConstantMockModel(-80.0), device="cpu", gamma=0.99)
        white_mate1 = chess.Board("6k1/5ppp/8/8/8/8/6P1/4R1K1 w - - 0 1")  # Unique Re8#
        for depth in (1, 2):
            res = MinimaxSearch(adv_agent, depth=depth, batch_size=64).search(white_mate1)
            self.assertEqual(white_mate1.san(res.best_move), "Re8#")
            self.assertAlmostEqual(res.score, ChessEnvironment.WIN_REWARD, places=4)

        # Adversarial constant heuristic strongly favors White (+80) on all non-terminal boards
        adv_black_agent = ValueIterationAgent(model=ConstantMockModel(80.0), device="cpu", gamma=0.99)
        black_mate1 = chess.Board("4r1k1/6p1/8/8/8/8/5PPP/6K1 b - - 0 1")  # Unique Re1#
        for depth in (1, 2):
            res = MinimaxSearch(adv_black_agent, depth=depth, batch_size=64).search(black_mate1)
            self.assertEqual(black_mate1.san(res.best_move), "Re1#")
            self.assertAlmostEqual(res.score, -ChessEnvironment.WIN_REWARD, places=4)

    def test_forced_mate_in_2_and_faster_mate_preference(self) -> None:
        agent = ValueIterationAgent(model=ConstantMockModel(0.0), device="cpu", gamma=0.99)
        # Unique forced mate-in-2 (3 plies): 1. Qe8+ Rxe8 2. Rxe8#
        mate_in_2 = chess.Board("2r3k1/5ppp/8/8/8/8/4Q3/4R1K1 w - - 0 1")
        res = MinimaxSearch(agent, depth=3, batch_size=256).search(mate_in_2)
        self.assertEqual(mate_in_2.san(res.best_move), "Qe8+")
        expected_mate2_score = (agent.gamma ** 2) * ChessEnvironment.WIN_REWARD
        self.assertAlmostEqual(res.score, expected_mate2_score, places=4)

        # If both mate-in-1 (Re8#) and other moves exist, depth 3 must strictly prefer mate-in-1 (+1.0)
        mate_1 = chess.Board("6k1/5ppp/8/8/8/8/6P1/4R1K1 w - - 0 1")
        res_fast = MinimaxSearch(agent, depth=3, batch_size=256).search(mate_1)
        self.assertEqual(mate_1.san(res_fast.best_move), "Re8#")
        self.assertAlmostEqual(res_fast.score, ChessEnvironment.WIN_REWARD, places=4)

    def test_stalemate_avoidance_and_seeking(self) -> None:
        # Classic stalemate trap: White Kf6, Qg5; Black Kh8. Qg5-g6 is stalemate (0.0), Qg5-g7# is mate (+1.0).
        avoid_stalemate = chess.Board("7k/8/5K2/6Q1/8/8/8/8 w - - 0 1")
        neutral = ValueIterationAgent(model=ConstantMockModel(0.0), device="cpu", gamma=0.99)
        res_win = MinimaxSearch(neutral, depth=2, batch_size=64).search(avoid_stalemate)
        self.assertEqual(avoid_stalemate.san(res_win.best_move), "Qg7#")
        self.assertAlmostEqual(res_win.score, ChessEnvironment.WIN_REWARD, places=4)

        # Black to move: 1...Kf2 immediately stalemates White (0.0), while every other move gives +50.0 * gamma.
        force_stalemate_white = chess.Board("8/8/8/8/8/5k1p/7P/7K b - - 0 1")
        white_favored = ValueIterationAgent(model=ConstantMockModel(50.0), device="cpu", gamma=0.99)
        res_draw = MinimaxSearch(white_favored, depth=2, batch_size=64).search(force_stalemate_white)
        self.assertEqual(force_stalemate_white.san(res_draw.best_move), "Kf2")
        self.assertAlmostEqual(res_draw.score, 0.0, places=4)

    def test_leaf_batches_flush_per_parent_and_stop_at_cutoff(self) -> None:
        board = chess.Board()
        batch_sizes = []

        def evaluate(encoded: bytearray) -> list[float]:
            size = len(encoded) // (17 * 8 * 8)
            batch_sizes.append(size)
            return [0.0] * size

        move, score, _, _, pruned, evaluated = chess.search(
            board, evaluate, depth=2, batch_size=8, top_k=0, gamma=1.0,
            claim_draw=True, win_reward=ChessEnvironment.WIN_REWARD,
        )
        self.assertEqual(move, next(iter(board.legal_moves)))
        self.assertEqual(score, 0.0)
        # Black has 20 replies after each first move. The first branch sets
        # alpha, then one batch suffices to cut off each of the other branches.
        self.assertEqual(batch_sizes, [8, 8, 4] + [8] * 19)
        self.assertEqual(pruned, 12 * 19)
        self.assertEqual(evaluated, sum(batch_sizes))

    def test_alpha_beta_prunes_branches(self) -> None:
        board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
        for batch_size in (1, 16):
            res_d2 = MinimaxSearch(self.agent, depth=2, batch_size=batch_size).search(board)
            self.assertGreater(res_d2.pruned_branches, 0)
            self.assertGreater(res_d2.leaf_batches, 0)

        tactical = chess.Board("4k3/8/8/3q4/4P3/8/4R3/4K3 w - - 0 1")
        _, _, brute_nodes = reference_bruteforce_minimax(
            tactical, self.agent, depth=3, gamma=self.agent.gamma
        )
        res_d3 = MinimaxSearch(self.agent, depth=3, batch_size=1).search(tactical)
        self.assertGreater(res_d3.pruned_branches, 0)
        self.assertLess(res_d3.nodes_visited, brute_nodes)

    def test_board_immutability_and_error_handling(self) -> None:
        board = chess.Board()
        board.push_san("e4")
        board.push_san("e5")
        fen_before = board.fen()
        stack_before = list(board.move_stack)

        searcher = MinimaxSearch(self.agent, depth=2, batch_size=32)
        move = searcher.select_move(board)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), fen_before)
        self.assertEqual(board.move_stack, stack_before)

        # Fool's mate checkmate board -> ValueError
        mate_board = chess.Board()
        for san in ("f3", "e5", "g4", "Qh4#"):
            mate_board.push_san(san)
        with self.assertRaises(ValueError):
            searcher.search(mate_board)

        with self.assertRaises(ValueError):
            MinimaxSearch(self.agent, depth=0)
        with self.assertRaises(ValueError):
            MinimaxSearch(self.agent, batch_size=0)
        with self.assertRaises(ValueError):
            MinimaxSearch(self.agent, gamma=0.0)

    def test_value_vit_noise_restoration_and_determinism(self) -> None:
        torch.manual_seed(0)
        vit = ValueViT()
        agent = ValueIterationAgent(model=vit, device="cpu", gamma=0.99)
        vit.train()
        vit.set_noise(True)
        searcher = MinimaxSearch(agent, depth=2, batch_size=64)

        board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        res1 = searcher.search(board)
        self.assertTrue(vit.training)
        self.assertTrue(vit.mlp_value_func.use_noise)

        vit.reset_noise()
        res2 = searcher.search(board)
        self.assertEqual(res1.best_move, res2.best_move)
        self.assertAlmostEqual(res1.score, res2.score, places=5)
        self.assertTrue(vit.training)
        self.assertTrue(vit.mlp_value_func.use_noise)

    def test_terminal_outcome_repetition_and_fifty_move_draw(self) -> None:
        self.assertEqual(MinimaxSearch.DEFAULT_DEPTH, 4)
        agent = ValueIterationAgent(model=ConstantMockModel(50.0), device="cpu")
        claims = MinimaxSearch(agent, depth=1, claim_draw=True)
        no_claims = MinimaxSearch(agent, depth=1, claim_draw=False)

        rep_board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"):
            rep_board.push_san(san)
        result = claims.search(rep_board)
        self.assertEqual(rep_board.san(result.best_move), "Ng8")
        self.assertEqual(result.score, 0.0)
        self.assertAlmostEqual(no_claims.search(rep_board).score, 50.0 * agent.gamma)

        fifty_board = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 99 60")
        self.assertEqual(claims.search(fifty_board).score, 0.0)
        self.assertAlmostEqual(no_claims.search(fifty_board).score, 50.0 * agent.gamma)

    def test_load_rl_bot_constructs_searcher(self) -> None:
        with patch("play.load_checkpoint", return_value=42):
            bot = play.load_rl_bot("checkpoint.pt", depth=2, batch_size=16, device=torch.device("cpu"))

        self.assertEqual(bot.episode, 42)
        self.assertEqual(bot.searcher.depth, 2)
        self.assertEqual(bot.searcher.batch_size, 16)


if __name__ == "__main__":
    unittest.main()
