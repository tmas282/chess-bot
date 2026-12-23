# Chess AI Bot

A chess-playing bot with Rust move generation and alpha-beta minimax, plus batched PyTorch inference and training in Python. The Rust backend uses [Shakmaty](https://crates.io/crates/shakmaty) for standard chess rules and notation.

This project was developed as a deep-dive learning exercise to thoroughly understand neural network architectures, policy/value estimation, and state representation in complex, adversarial board games.

## 🚀 Quick Setup

### Method 1: Local Setup (Using uv)

This project uses [uv](https://github.com/astral-sh/uv), an extremely fast Python package installer and resolver, to manage dependencies and virtual environments.

#### Prerequisites:

Install Python 3.12, Rust 1.97 or newer with Cargo, and `uv` for the same operating system. On Windows, use the MSVC Rust toolchain and the C++ build tools.

If you don't have `uv` yet, install it via:

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

#### Clone the repository:

```bash
git clone https://github.com/tmas282/chess-bot.git
cd chess-bot
```

#### Create a virtual environment:
Using uv, you can spin up an optimized virtual environment instantly:

```bash
uv venv
```

#### Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

#### Install the project packages:

```bash
uv sync
```

`uv sync` builds the Rust extension. Rebuild after editing Rust with `uv sync --reinstall-package chess-bot`.

---

### Method 2: Containerized Setup (Using Docker)
If you prefer to keep your host machine clean or want a drop-in environment where everything "just works," you can use the provided multi-stage Dockerfile.

#### Build the Docker Image:
From the root of the repository, build the optimized slim image:

```bash
docker build -t chess-bot .
```
#### Access the Interactive Docker Shell
To hop inside the container and manually interact with the files, run tests, or execute arbitrary Python scripts:

```bash
docker run --gpus all -it chess-bot /bin/bash
```
Once inside the shell, the virtual environment is already loaded into your PATH, so you can run Python scripts directly (e.g., python your_script.py).

## Search performance test

Run this opt-in benchmark from the repository root in PowerShell. It uses the latest RL checkpoint by default and writes one CSV row per position, depth, batch size, repeat, and device. The CSV includes wall-clock time, neural-network calls and positions, pruning counts, and the selected move. The benchmark has no timing thresholds and is excluded from unittest discovery.

```powershell
uv run python -m tests.benchmark_search --device all --depths 2 3 --batch-sizes 1 8 16 32 512 --output search_benchmark.csv
```

Use `--device cpu` or `--device cuda` for a single device. With `all`, the benchmark runs on CPU and also uses CUDA when available. `--checkpoint` selects a specific checkpoint, and `--repeats` sets the number of measurements per configuration (default 3).

Launch the game and set the device, maximum depth, and batch size under **Search settings**. Use **Load checkpoint** to select a model.

```powershell
uv run python play.py
```
