from __future__ import annotations

import glob
import math
import random
import os
import queue
import re
import textwrap
import threading
from time import perf_counter
from dataclasses import dataclass

import torch

from chess import chess
from agent.environment import ChessEnvironment
from agent.search import MinimaxSearch, SearchResult
from agent.value_agent import ValueIterationAgent
from agent.value_vit import ValueViT
from utils import get_device, load_checkpoint

WHITE_GLYPHS = {
    chess.KING: "♔",
    chess.QUEEN: "♕",
    chess.ROOK: "♖",
    chess.BISHOP: "♗",
    chess.KNIGHT: "♘",
    chess.PAWN: "♙",
}

BLACK_GLYPHS = {
    chess.KING: "♚",
    chess.QUEEN: "♛",
    chess.ROOK: "♜",
    chess.BISHOP: "♝",
    chess.KNIGHT: "♞",
    chess.PAWN: "♟",
}

# GUI theme constants
BG_MAIN = "#1E1E24"
BG_CARD = "#2A2A32"
FG_TEXT = "#ECEEF2"
ACCENT_COLOR = "#4E8DF5"
LIGHT_SQ = "#F0D9B5"
DARK_SQ = "#B58863"
LAST_LIGHT_SQ = "#CDD26A"
LAST_DARK_SQ = "#AAA23A"
SELECTED_SQ = "#5F9EA0"
CHECK_SQ = "#E05252"

SQUARE_SIZE = 72
BOARD_PX = SQUARE_SIZE * 8

_EPISODE_RE = re.compile(r"checkpoint_ep_(\d+)\.pt$")


@dataclass
class RLBot:
    """Loaded RL Final ValueViT checkpoint paired with MinimaxSearch."""

    checkpoint_path: str
    episode: int
    searcher: MinimaxSearch

    @property
    def name(self) -> str:
        return f"RL Final (ep {self.episode}, d={self.searcher.depth})"

    @property
    def tag(self) -> str:
        return f"RL Final ({os.path.basename(self.checkpoint_path)}, ep {self.episode}, d={self.searcher.depth})"


def find_final_rl(checkpoint_dir: str = "checkpoints") -> str:
    """Finds the highest-episode RL checkpoint (falling back to checkpoint_interrupted.pt)."""
    ep_candidates: list[tuple[int, float, str]] = []
    for path in glob.glob(os.path.join(checkpoint_dir, "checkpoint_ep_*.pt")):
        match = _EPISODE_RE.search(os.path.basename(path))
        if match:
            ep_candidates.append((int(match.group(1)), os.path.getmtime(path), path))

    if ep_candidates:
        ep_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return ep_candidates[0][2]

    interrupted_path = os.path.join(checkpoint_dir, "checkpoint_interrupted.pt")
    if os.path.isfile(interrupted_path):
        return interrupted_path

    raise FileNotFoundError(
        f"No RL checkpoints found in '{checkpoint_dir}' "
        "(expected checkpoint_ep_*.pt or checkpoint_interrupted.pt)"
    )


def load_rl_bot(
    checkpoint_path: str,
    depth: int,
    batch_size: int,
    device: torch.device,
) -> RLBot:
    """Loads the RL checkpoint with exploration noise disabled and wraps it in MinimaxSearch."""
    model = ValueViT().to(device)
    episode = load_checkpoint(checkpoint_path, value_net=model, device=device)
    model.eval()
    model.set_noise(False)

    agent = ValueIterationAgent(model=model, device=device)
    searcher = MinimaxSearch(
        agent=agent,
        depth=depth,
        batch_size=batch_size,
        claim_draw=True,
    )
    return RLBot(
        checkpoint_path=checkpoint_path,
        episode=episode,
        searcher=searcher,
    )


def make_pgn_game(
    initial_fen: str,
    move_list: list[chess.Move],
    white_label: str,
    black_label: str,
    result_str: str,
    reason_str: str,
    event_round: int,
) -> str:
    """Constructs a PGN main line from the played moves."""
    headers = {
        "Event": "Human vs RL Final (Minimax)",
        "Site": "?",
        "Date": "????.??.??",
        "Round": str(event_round),
        "White": white_label,
        "Black": black_label,
        "Result": result_str,
        "Termination": reason_str,
    }
    board = chess.Board(initial_fen)
    fen = board.fen()
    if fen != chess.STARTING_FEN:
        headers["FEN"] = fen
        headers["SetUp"] = "1"

    header_lines = []
    for key, value in headers.items():
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        header_lines.append(f'[{key} "{escaped}"]')

    moves = []
    for index, move in enumerate(move_list):
        if board.turn == chess.WHITE:
            moves.append(f"{board.fullmove_number}.")
        elif index == 0:
            moves.append(f"{board.fullmove_number}...")
        moves.append(board.san(move))
        board.push(move)
    moves.append(result_str)
    return "\n".join(header_lines) + "\n\n" + textwrap.fill(" ".join(moves), width=80)


class PlayChessGUI:
    """Interactive Tkinter desktop GUI for playing against the RL Final Machine."""

    def __init__(
        self,
        root,
        bot: RLBot,
    ) -> None:
        import tkinter as tk

        self.tk = tk
        self.root = root
        self.bot = bot
        self.human_color = chess.WHITE

        self.search_started: float | None = None
        self.last_search_time: float | None = None
        self.is_thinking: bool = False
        self.game_over: bool = False
        self.poll_after_id: str | None = None
        self.copy_reset_after_id: str | None = None
        self.closed: bool = False
        self.flipped: bool = self.human_color == chess.BLACK
        self.result_queue: queue.SimpleQueue = queue.SimpleQueue()

        self.game_idx: int = 0

        self.initial_fen: str = chess.STARTING_FEN
        self.board: chess.Board = chess.Board()
        self.played_moves: list[chess.Move] = []
        self.last_move: chess.Move | None = None
        self.status_text: str = "Your move"
        self.selected_square: int | None = None
        self.legal_targets: dict[int, list[chess.Move]] = {}

        self.depth_var = tk.StringVar(value=str(self.bot.searcher.depth))
        self.batch_size_var = tk.StringVar(value=str(self.bot.searcher.batch_size))
        self.device_var = tk.StringVar(value=self.bot.searcher.agent.device.type)
        self.gamma_var = tk.StringVar(value=str(self.bot.searcher.gamma))
        self.win_reward_var = tk.StringVar(value=str(self.bot.searcher.win_reward))
        self.claim_draw_var = tk.BooleanVar(value=self.bot.searcher.claim_draw)
        self.top_k_var = tk.StringVar(value="0")
        self.max_plies_var = tk.StringVar(value=str(ChessEnvironment.CLIP_THRESHOLD))
        self.opening_plies_var = tk.StringVar(value="0")
        self.seed_var = tk.StringVar(value="42")
        self.max_plies = ChessEnvironment.CLIP_THRESHOLD
        self.opening_plies = 0
        self.seed = 42
        self.top_k = 0
        self.last_candidates = []
        self.fen_var = tk.StringVar()
        self.displayed_fen: str | None = None

        self._configure_window()
        self._build_layout()

        self.start_game(1)
        self._poll_worker_queue()

    def _configure_window(self) -> None:
        self.root.title(f"Chess Bot — Human vs {self.bot.name}")
        self.root.configure(bg=BG_MAIN)
        self.root.minsize(920, 600)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self) -> None:
        from tkinter import ttk

        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        board_column = ttk.Frame(main)
        board_column.pack(side="left", anchor="n")
        self.board_canvas = self.tk.Canvas(
            board_column, width=BOARD_PX, height=BOARD_PX, highlightthickness=0
        )
        self.board_canvas.pack()
        self.board_canvas.bind("<Button-1>", self._on_board_click)

        sidebar = ttk.Frame(main, padding=(12, 0, 0, 0))
        sidebar.pack(side="left", fill="both", expand=True)
        self.status_label = ttk.Label(sidebar, wraplength=320)
        self.status_label.pack(fill="x")
        self.search_time_label = ttk.Label(sidebar)
        self.search_time_label.pack(fill="x", pady=(0, 8))

        settings = ttk.LabelFrame(sidebar, text="Search settings", padding=8)
        settings.pack(fill="x")
        fields = (
            ("Max depth", self.depth_var),
            ("Batch size", self.batch_size_var),
            ("Discount (gamma)", self.gamma_var),
            ("Win reward", self.win_reward_var),
            ("Top candidates", self.top_k_var),
            ("Max game plies", self.max_plies_var),
            ("Random opening plies", self.opening_plies_var),
            ("Opening seed", self.seed_var),
        )
        for index, (label, variable) in enumerate(fields):
            row, pair = divmod(index, 2)
            column = pair * 2
            ttk.Label(settings, text=label).grid(row=row, column=column, sticky="w", padx=3)
            ttk.Entry(settings, textvariable=variable, width=7).grid(row=row, column=column + 1)
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        ttk.Label(settings, text="Device").grid(row=4, column=0, sticky="w", padx=3)
        ttk.Combobox(settings, textvariable=self.device_var, values=devices, state="readonly", width=7).grid(
            row=4, column=1
        )
        ttk.Checkbutton(settings, text="Claim draws", variable=self.claim_draw_var).grid(
            row=4, column=2, columnspan=2, sticky="w"
        )
        self.apply_settings_btn = ttk.Button(settings, text="Apply", command=self._apply_settings)
        self.apply_settings_btn.grid(row=5, column=0, sticky="w", pady=(6, 0))
        self.checkpoint_btn = ttk.Button(settings, text="Load checkpoint", command=self._load_checkpoint)
        self.checkpoint_btn.grid(row=5, column=2, columnspan=2, pady=(6, 0))
        self.candidates_label = ttk.Label(sidebar, wraplength=410)
        self.candidates_label.pack(fill="x")

        position = ttk.LabelFrame(sidebar, text="FEN", padding=8)
        position.pack(fill="x", pady=8)
        ttk.Entry(position, textvariable=self.fen_var, width=38).pack(fill="x")
        fen_actions = ttk.Frame(position)
        fen_actions.pack(fill="x", pady=(6, 0))
        self.set_fen_btn = ttk.Button(fen_actions, text="Set FEN", command=self.set_fen)
        self.set_fen_btn.pack(side="left")
        ttk.Button(fen_actions, text="Copy current FEN", command=self.copy_fen).pack(side="left")

        actions = ttk.Frame(sidebar)
        actions.pack(fill="x")
        self.new_game_btn = ttk.Button(actions, text="New game", command=lambda: self.start_game(self.game_idx + 1))
        self.new_game_btn.grid(row=0, column=0)
        self.swap_side_btn = ttk.Button(actions, text="Swap sides", command=self.swap_side)
        self.swap_side_btn.grid(row=0, column=1)
        self.undo_btn = ttk.Button(actions, text="Undo", command=self.undo_human_turn)
        self.undo_btn.grid(row=1, column=0)
        ttk.Button(actions, text="Flip board", command=self.flip_board).grid(row=1, column=1)
        self.copy_pgn_btn = ttk.Button(actions, text="Copy PGN", command=self.copy_pgn)
        self.copy_pgn_btn.grid(row=0, column=2)
        ttk.Button(actions, text="Save PGN", command=self.save_current_pgn).grid(row=1, column=2)

        ttk.Label(sidebar, text="Moves").pack(anchor="w", pady=(8, 2))
        self.history_text = self.tk.Text(sidebar, width=32, height=10, state="disabled")
        self.history_text.pack(fill="both", expand=True)

    def _apply_settings(self) -> None:
        if self.is_thinking:
            return
        try:
            depth = int(self.depth_var.get())
            batch_size = int(self.batch_size_var.get())
            gamma = float(self.gamma_var.get())
            win_reward = float(self.win_reward_var.get())
            top_k = int(self.top_k_var.get())
            max_plies = int(self.max_plies_var.get())
            opening_plies = int(self.opening_plies_var.get())
            seed = int(self.seed_var.get())
            if depth < 1:
                raise ValueError("Max depth must be positive.")
            if batch_size < 1 or max_plies < 1:
                raise ValueError("Batch size and max game plies must be positive.")
            if not 0 < gamma <= 1:
                raise ValueError("Gamma must be in (0, 1].")
            if not math.isfinite(win_reward) or win_reward <= 0:
                raise ValueError("Win reward must be finite and positive.")
            if top_k < 0 or opening_plies < 0:
                raise ValueError("Top candidates and random opening plies must be nonnegative.")
            device = torch.device(self.device_var.get())
            if device.type != self.bot.searcher.agent.device.type:
                self.bot = load_rl_bot(
                    self.bot.checkpoint_path,
                    depth,
                    batch_size,
                    device,
                )
            searcher = self.bot.searcher
            searcher.depth = depth
            searcher.batch_size = batch_size
            searcher.gamma = gamma
            searcher.win_reward = win_reward
            searcher.claim_draw = self.claim_draw_var.get()
            self.top_k = top_k
            self.max_plies = max_plies
            self.opening_plies = opening_plies
            self.seed = seed
            self.last_candidates = []
        except (ValueError, RuntimeError, OSError) as exc:
            self.device_var.set(self.bot.searcher.agent.device.type)
            self.status_text = str(exc)
        else:
            self.status_text = f"Max depth {depth}, batch size {batch_size}, device {device.type.upper()}"
            if not self.game_over:
                if self._game_result()[0] != "*":
                    self._finish_current_game()
                elif self.board.turn != self.human_color:
                    self._trigger_bot_ply()
        self._refresh_controls_and_status()

    def _load_checkpoint(self) -> None:
        from tkinter import filedialog, messagebox

        if self.is_thinking:
            return
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("PyTorch checkpoints", "*.pt")])
        if not path:
            return
        current = self.bot.searcher
        try:
            bot = load_rl_bot(
                path,
                current.depth,
                current.batch_size,
                current.agent.device,
            )
        except Exception as exc:
            messagebox.showerror("Could not load chess model", str(exc), parent=self.root)
            return
        bot.searcher.gamma = current.gamma
        bot.searcher.win_reward = current.win_reward
        bot.searcher.claim_draw = current.claim_draw
        self.bot = bot
        self.status_text = f"Loaded {os.path.basename(path)}"
        self.last_candidates = []
        self._refresh_controls_and_status()
        if not self.game_over and self.board.turn != self.human_color:
            self._trigger_bot_ply()

    def set_fen(self) -> None:
        if self.is_thinking:
            return
        try:
            board = chess.Board(self.fen_var.get().strip())
        except ValueError as exc:
            self.status_text = f"Invalid FEN: {exc}"
            self._refresh_controls_and_status()
            return
        self.start_game(self.game_idx + 1, board=board)

    def copy_fen(self) -> None:
        fen = self.board.fen()
        self.fen_var.set(fen)
        self.root.clipboard_clear()
        self.root.clipboard_append(fen)

    def start_game(self, game_idx: int, *, board: chess.Board | None = None) -> None:
        if self.is_thinking or self.closed:
            return
        self.is_thinking = False
        self.game_over = False
        self.game_idx = game_idx
        self.last_search_time = None
        self.last_candidates = []
        self.selected_square = None
        self.legal_targets = {}

        if board is None:
            board = chess.Board()
            rng = random.Random(self.seed + game_idx - 1)
            for _ in range(self.opening_plies):
                if board.outcome(claim_draw=self.bot.searcher.claim_draw) is not None:
                    break
                board.push(rng.choice(list(board.legal_moves)))
            board = board.copy(stack=False)
        self.board = board
        self.initial_fen = board.fen()
        self.fen_var.set(self.initial_fen)
        self.played_moves = []
        self.last_move = None

        self.status_text = (
            "Your move" if self.board.turn == self.human_color else f"{self.bot.name} thinking..."
        )

        if self._game_result()[0] != "*":
            self._finish_current_game()
            return
        self._refresh_all()
        if self.board.turn != self.human_color:
            self._trigger_bot_ply()

    def swap_side(self) -> None:
        if self.closed or self.is_thinking:
            return
        self.human_color = chess.BLACK if self.human_color == chess.WHITE else chess.WHITE
        self.flipped = self.human_color == chess.BLACK
        self.start_game(self.game_idx + 1)

    def undo_human_turn(self) -> None:
        if self.closed or self.is_thinking or not self.played_moves:
            return

        self.board.pop()
        self.played_moves.pop()
        while self.played_moves and self.board.turn != self.human_color:
            self.board.pop()
            self.played_moves.pop()

        self.game_over = False
        self.last_move = self.played_moves[-1] if self.played_moves else None
        self.selected_square = None
        self.legal_targets = {}
        self.status_text = (
            "Your move" if self.board.turn == self.human_color else f"{self.bot.name} thinking..."
        )
        self._refresh_all()

        if self.board.turn != self.human_color:
            self._trigger_bot_ply()

    def flip_board(self) -> None:
        self.flipped = not self.flipped
        self._refresh_all()

    def _game_result(self) -> tuple[str, str]:
        outcome = self.board.outcome(claim_draw=self.bot.searcher.claim_draw)
        if outcome is not None:
            return outcome.result(), outcome.reason
        if len(self.played_moves) >= self.max_plies:
            return "1/2-1/2", "Max plies reached"
        return "*", "Interrupted"

    def _current_pgn(self) -> str:
        result_str, reason_str = self._game_result()
        white, black = ("Human", self.bot.tag) if self.human_color == chess.WHITE else (self.bot.tag, "Human")
        return make_pgn_game(
            self.initial_fen,
            self.played_moves,
            white,
            black,
            result_str,
            reason_str,
            self.game_idx,
        )
    def copy_pgn(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self._current_pgn())
        self.copy_pgn_btn.config(text="Copied!")
        if self.copy_reset_after_id is not None:
            try:
                self.root.after_cancel(self.copy_reset_after_id)
            except Exception:
                pass
        self.copy_reset_after_id = self.root.after(
            1500, lambda: self.copy_pgn_btn.config(text="Copy PGN") if not self.closed else None
        )

    def save_current_pgn(self) -> None:
        from tkinter import filedialog, messagebox

        path = filedialog.asksaveasfilename(
            parent=self.root, defaultextension=".pgn", filetypes=[("PGN", "*.pgn")]
        )
        if path:
            try:
                with open(path, "w", encoding="utf-8") as file:
                    file.write(self._current_pgn() + "\n")
            except OSError as exc:
                messagebox.showerror("Could not save PGN", str(exc), parent=self.root)

    def _canvas_xy_to_square(self, x: int, y: int) -> int | None:
        col = x // SQUARE_SIZE
        row = y // SQUARE_SIZE
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        rank = row if self.flipped else 7 - row
        file_idx = 7 - col if self.flipped else col
        return chess.square(file_idx, rank)

    def _choose_promotion_move(self, candidates: list[chess.Move]) -> chess.Move | None:
        tk = self.tk
        chosen: list[chess.Move | None] = [None]

        dialog = tk.Toplevel(self.root)
        dialog.title("Choose Promotion")
        dialog.configure(bg=BG_CARD)
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)

        tk.Label(
            dialog,
            text="Promote pawn to:",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=8,
        ).pack()

        btn_row = tk.Frame(dialog, bg=BG_CARD, padx=12, pady=10)
        btn_row.pack()

        glyphs = WHITE_GLYPHS if self.human_color == chess.WHITE else BLACK_GLYPHS
        names = {
            chess.QUEEN: "Queen",
            chess.ROOK: "Rook",
            chess.BISHOP: "Bishop",
            chess.KNIGHT: "Knight",
        }
        by_promo = {m.promotion: m for m in candidates if m.promotion is not None}
        for piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            if piece_type not in by_promo:
                continue
            move = by_promo[piece_type]

            def pick(m: chess.Move = move) -> None:
                chosen[0] = m
                dialog.destroy()

            tk.Button(
                btn_row,
                text=f"{glyphs[piece_type]} {names[piece_type]}",
                command=pick,
                bg="#363642",
                fg=FG_TEXT,
                activebackground=ACCENT_COLOR,
                activeforeground="#FFFFFF",
                relief="flat",
                font=("Segoe UI Symbol", 11),
                padx=10,
                pady=6,
                cursor="hand2",
            ).pack(side="left", padx=4)

        self.root.wait_window(dialog)
        return chosen[0]

    def _on_board_click(self, event) -> None:
        if (
            self.closed
            or self.game_over
            or self.is_thinking
            or self.board.turn != self.human_color
        ):
            return

        sq = self._canvas_xy_to_square(event.x, event.y)
        if sq is None:
            return

        if self.selected_square is not None and sq in self.legal_targets:
            candidate_moves = self.legal_targets[sq]
            move = (
                candidate_moves[0]
                if len(candidate_moves) == 1
                else self._choose_promotion_move(candidate_moves)
            )
            if move is None:
                return
            self._apply_human_move(move)
            return

        piece = self.board.piece_at(sq)
        if piece is not None and piece.color == self.human_color:
            if self.selected_square == sq:
                self.selected_square = None
                self.legal_targets = {}
            else:
                targets: dict[int, list[chess.Move]] = {}
                for move in self.board.legal_moves:
                    if move.from_square == sq:
                        targets.setdefault(move.to_square, []).append(move)
                self.selected_square = sq
                self.legal_targets = targets
        else:
            self.selected_square = None
            self.legal_targets = {}

        self._draw_board()

    def _apply_human_move(self, move: chess.Move) -> None:
        self.board.push(move)
        self.played_moves.append(move)
        self.last_move = move
        self.selected_square = None
        self.legal_targets = {}

        if self._game_result()[0] != "*":
            self._finish_current_game()
            return

        self.status_text = f"{self.bot.name} thinking..."
        self._refresh_all()
        self._trigger_bot_ply()

    def _trigger_bot_ply(self) -> None:
        if self.closed or self.game_over or self.is_thinking:
            return

        if self._game_result()[0] != "*":
            self._finish_current_game()
            return

        self.is_thinking = True
        self.search_started = perf_counter()
        board_snapshot = self.board.copy(stack=True)
        self._refresh_controls_and_status()

        def worker() -> None:
            try:
                result = self.bot.searcher.search(board_snapshot, top_k=self.top_k)
            except Exception as exc:
                result = exc

            if not self.closed:
                self.result_queue.put(result)

        threading.Thread(target=worker, daemon=True).start()

    def _poll_worker_queue(self) -> None:
        if self.closed:
            return
        while True:
            try:
                payload = self.result_queue.get_nowait()
            except queue.Empty:
                break
            self._apply_bot_result(payload)

        if not self.closed:
            if self.is_thinking:
                self._refresh_search_time()
            self.poll_after_id = self.root.after(20, self._poll_worker_queue)

    def _apply_bot_result(self, result: SearchResult | Exception) -> None:
        self.is_thinking = False
        self.search_started = None
        if isinstance(result, Exception):
            self.status_text = f"Error: {result}"
            self._refresh_controls_and_status()
            return

        self.last_search_time = result.elapsed_sec
        self.last_candidates = result.top_candidates
        move = result.best_move
        self.board.push(move)
        self.played_moves.append(move)
        self.last_move = move

        if self._game_result()[0] != "*":
            self._finish_current_game()
            return

        self.status_text = (
            "Your move" if self.board.turn == self.human_color else f"{self.bot.name} thinking..."
        )
        self._refresh_all()

    def _finish_current_game(self) -> None:
        self.game_over = True
        self.is_thinking = False

        result_str, reason_str = self._game_result()

        if result_str == "1/2-1/2":
            summary = "Draw"
        else:
            winner_color = chess.WHITE if result_str == "1-0" else chess.BLACK
            winner = "Human" if winner_color == self.human_color else self.bot.name
            summary = f"{winner} wins"
        self.status_text = f"{result_str} · {reason_str} ({summary})"

        self._refresh_all()

    def _refresh_all(self) -> None:
        fen = self.board.fen()
        if fen != self.displayed_fen:
            self.displayed_fen = fen
            self.fen_var.set(fen)
        self._draw_board()
        self._refresh_controls_and_status()
        self._refresh_history()

    def _draw_board(self) -> None:
        canvas = self.board_canvas
        canvas.delete("all")

        highlight_squares = (
            {self.last_move.from_square, self.last_move.to_square}
            if self.last_move is not None
            else set()
        )
        check_sq = self.board.king(self.board.turn) if self.board.is_check() else None

        for row in range(8):
            rank = row if self.flipped else 7 - row
            for col in range(8):
                file_idx = 7 - col if self.flipped else col
                sq = chess.square(file_idx, rank)
                is_light = (file_idx + rank) % 2 == 1

                if sq == check_sq:
                    fill = CHECK_SQ
                elif sq == self.selected_square:
                    fill = SELECTED_SQ
                elif sq in highlight_squares:
                    fill = LAST_LIGHT_SQ if is_light else LAST_DARK_SQ
                else:
                    fill = LIGHT_SQ if is_light else DARK_SQ

                x0 = col * SQUARE_SIZE
                y0 = row * SQUARE_SIZE
                x1 = x0 + SQUARE_SIZE
                y1 = y0 + SQUARE_SIZE
                canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="")

                coord_color = DARK_SQ if is_light else LIGHT_SQ
                if col == 0:
                    canvas.create_text(
                        x0 + 5,
                        y0 + 5,
                        text=str(rank + 1),
                        anchor="nw",
                        fill=coord_color,
                        font=("Segoe UI", 9, "bold"),
                    )
                if row == 7:
                    canvas.create_text(
                        x1 - 5,
                        y1 - 4,
                        text=chr(ord("a") + file_idx),
                        anchor="se",
                        fill=coord_color,
                        font=("Segoe UI", 9, "bold"),
                    )

                piece = self.board.piece_at(sq)
                if piece is not None:
                    cx = x0 + SQUARE_SIZE / 2
                    cy = y0 + SQUARE_SIZE / 2
                    if piece.color == chess.WHITE:
                        glyph = WHITE_GLYPHS[piece.piece_type]
                        canvas.create_text(
                            cx + 1, cy + 1, text=glyph, fill="#1C1C1C", font=("Segoe UI Symbol", 42)
                        )
                        canvas.create_text(
                            cx, cy, text=glyph, fill="#FFFFFF", font=("Segoe UI Symbol", 42)
                        )
                    else:
                        glyph = BLACK_GLYPHS[piece.piece_type]
                        canvas.create_text(
                            cx + 1, cy + 1, text=glyph, fill="#D8D8DF", font=("Segoe UI Symbol", 42)
                        )
                        canvas.create_text(
                            cx, cy, text=glyph, fill="#18181C", font=("Segoe UI Symbol", 42)
                        )

                if sq in self.legal_targets:
                    cx = x0 + SQUARE_SIZE / 2
                    cy = y0 + SQUARE_SIZE / 2
                    if piece is not None or self.board.is_en_passant(self.legal_targets[sq][0]):
                        r = SQUARE_SIZE * 0.42
                        canvas.create_oval(
                            cx - r, cy - r, cx + r, cy + r, outline="#2E6F40", width=4
                        )
                    else:
                        r = SQUARE_SIZE * 0.14
                        canvas.create_oval(
                            cx - r, cy - r, cx + r, cy + r, fill="#2E6F40", outline=""
                        )

    def _refresh_search_time(self) -> None:
        if self.search_started is not None:
            text = f"Searching: {perf_counter() - self.search_started:.2f} s"
        elif self.last_search_time is not None:
            text = f"Last search: {self.last_search_time:.2f} s"
        else:
            text = "Search time: —"
        self.search_time_label.config(text=text)

    def _refresh_controls_and_status(self) -> None:
        self._refresh_search_time()
        color = "White" if self.human_color == chess.WHITE else "Black"
        self.status_label.config(text=f"You play {color} · {self.status_text}")
        state = "disabled" if self.is_thinking else "normal"
        candidates = " · ".join(f"{san} {score:+.2f}" for san, score in self.last_candidates)
        self.candidates_label.config(text=f"Last search: {candidates}" if candidates else "")
        for button in (self.apply_settings_btn, self.checkpoint_btn, self.set_fen_btn, self.new_game_btn, self.swap_side_btn):
            button.config(state=state)
        self.undo_btn.config(state=state if self.played_moves else "disabled")

    def _refresh_history(self) -> None:
        moves = self._current_pgn().split("\n\n", 1)[1]
        self.history_text.config(state="normal")
        self.history_text.delete("1.0", "end")
        self.history_text.insert("1.0", moves)
        self.history_text.see("end")
        self.history_text.config(state="disabled")

    def _on_close(self) -> None:
        self.closed = True
        if self.poll_after_id is not None:
            try:
                self.root.after_cancel(self.poll_after_id)
            except Exception:
                pass
        if self.copy_reset_after_id is not None:
            try:
                self.root.after_cancel(self.copy_reset_after_id)
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    try:
        try:
            checkpoint = find_final_rl()
        except FileNotFoundError:
            checkpoint = filedialog.askopenfilename(
                parent=root, title="Select a chess model checkpoint", filetypes=[("PyTorch checkpoints", "*.pt")]
            )
            if not checkpoint:
                root.destroy()
                return
        bot = load_rl_bot(
            checkpoint,
            depth=MinimaxSearch.DEFAULT_DEPTH,
            batch_size=MinimaxSearch.DEFAULT_BATCH_SIZE,
            device=get_device(),
        )
    except Exception as exc:
        messagebox.showerror("Could not load chess model", str(exc), parent=root)
        root.destroy()
        return

    PlayChessGUI(root, bot)
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
