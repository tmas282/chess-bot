# System architecture

Rust owns the chess rules and traverses the search tree. Python manages the Tkinter game, runs
neural network inference, and trains the value model. The desktop app and the trainers use the same
native board implementation and model input layout.

```mermaid
flowchart LR
    GUI["Tkinter app"] -->|"Board and search settings"| Wrapper["Python MinimaxSearch"]
    Wrapper -->|"PyO3 call"| Search["Rust alpha-beta search"]
    Search -->|"Best move and search metrics"| Wrapper
    Wrapper -->|"Bot move"| GUI
    Search --- Board["Rust board and rules via Shakmaty"]
    Search -->|"Encoded leaf batch via callback"| Model["PyTorch ValueViT"]
    Model -->|"One value per position"| Search

    Data["Lichess Parquet positions"] --> Supervised["Supervised pretraining"]
    Supervised -->|"Initial weights"| RL["RL self-play"]
    Board -->|"Legal moves and outcomes"| RL
    RL -->|"Trained weights"| Checkpoint["RL checkpoint"]
    Checkpoint -->|"Load weights for inference"| Model
```

## Rust and Python interface

Maturin builds the PyO3 extension as `chess._native`. The Python `chess` module exports its board,
move, notation, encoding, and search APIs. Inside a search call, the Rust adapter clones the board
and releases Python's interpreter lock for traversal. When a batch is ready, it calls Python with
a `bytearray` of packed positions. Python views the data as a `(batch, 17, 8, 8)` tensor and returns
one finite score per position in batch order. [Python exports](../chess/chess.py) ·
[Rust adapter](../engine/search_python.rs)

## Board representation

The native board stores a Shakmaty position plus a stack of previous positions and moves. The
position includes side to move, castling rights, en passant state, and move counters. The stack
supports undo and repetition detection. A board created from a FEN starts with an empty move stack.
[Native board](../engine/board.rs)

The environment encoder exposes the model view as a `uint8` tensor of shape `(17, 8, 8)`. Each
position occupies 1,088 bytes. Within a plane, the first spatial index is rank and the second is
file, both zero-based from `a1`. [Environment encoder](../agent/environment.py)

| Planes | Contents |
| --- | --- |
| 0–5 | White pawns, knights, bishops, rooks, queens, and king, one plane per piece type |
| 6–11 | Black pieces in the same order |
| 12 | Ones for White to move, zeros for Black to move |
| 13–14 | White queenside and kingside castling rights |
| 15–16 | Black queenside and kingside castling rights |

Piece planes mark occupied squares with ones. A castling plane is uniformly one when the
corresponding right is available and zero otherwise. Move history, en passant state, and move
counters live in the Rust position or its history. The search uses that information for legality and
draw detection before requesting a network evaluation. Supervised training can also encode a FEN
directly as a diagram, including positions that the playable board constructor would reject.

## Repository layout

| Path | Role |
| --- | --- |
| [`engine/`](../engine/) | Rust board, encoding, alpha-beta search, and PyO3 adapter |
| [`chess/`](../chess/) | Python exports and type stubs for the native extension |
| [`agent/`](../agent/) | Chess environment, replay buffer, ValueViT, search wrapper, and trainers |
| [`play.py`](../play.py) | Tkinter play, checkpoint loading, and FEN and PGN controls |
| [`utils.py`](../utils.py) | Device selection, checkpoint serialization, and training plots |
| [`tests/`](../tests/) | Native board and search tests, plus the opt-in search benchmark |
| `dataset/` and `checkpoints/` | Ignored local directories for training data and model checkpoints |

Continue with [search and inference](search.md), [model and training](training.md), or the
[setup and run commands](../README.md).
