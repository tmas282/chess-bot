# Chess AI Bot

Play chess against a bot that combines a Rust rules engine and alpha-beta search with a PyTorch model. The project explores how to represent chess positions, learn their value from data and self-play, and use that value to choose moves.

[System architecture and diagram](docs/architecture.md)

## Requirements

- Python 3.12 and `uv` for the same operating system.
- Rust 1.97 or newer with Cargo and a native linker. On Windows, use the MSVC Rust toolchain and C++ build tools.
- Tkinter and a graphical session for desktop play.

## Set up the project

From the repository root, install the dependencies and build the `chess._native` extension.

```sh
uv sync
```

After changing Rust code, rebuild the extension with `uv sync --reinstall-package chess-bot`.

## Play against the bot

```sh
uv run python play.py
```

Tkinter opens and loads `final.pt` from the repository root. Under **Search settings**, set the depth, batch size, or device and click **Apply**. Use **Load checkpoint** to switch models. The app offers CUDA when PyTorch detects it.

## Train the value model

Start with supervised pretraining. It reads Parquet files in `dataset/` and downloads the Lichess dataset from Kaggle if the files are absent. It writes epoch checkpoints and `checkpoints/checkpoint_supervised_final.pt`.

```sh
uv run python -m agent.train_supervised
```

Start reinforcement learning through self-play. It loads the final supervised weights when available and starts from fresh weights otherwise. It saves periodic checkpoints under `checkpoints/` and writes `training_curves.png` once it has loss data to plot.

```sh
uv run python -m agent.train_rl
```

Resume from an RL checkpoint by passing its path.

```sh
uv run python -m agent.train_rl --resume checkpoints/checkpoint_ep_250.pt
```

[Training and checkpoint details](docs/training.md)

## Run the tests

```sh
uv run python -m unittest discover -s tests -v
```

To exercise the trained engine without opening the GUI, run the short CPU benchmark. It loads `final.pt` and writes search timings, model calls, evaluated positions, pruning counts, and selected moves to a CSV.

```sh
uv run python -m tests.benchmark_search --device cpu --depths 1 --batch-sizes 8 --repeats 1 --output search_benchmark.csv
```

Use `--checkpoint` to choose another model. The benchmark also accepts multiple depths and batch sizes, and `--device all` includes CUDA when available.
