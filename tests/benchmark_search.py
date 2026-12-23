"""Opt-in performance test for batched minimax with a trained checkpoint."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter
from typing import TextIO

import torch

from chess import chess
from play import find_final_rl, load_rl_bot


POSITIONS = (
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "4k3/8/8/3q4/4P3/8/4R3/4K3 w - - 0 1",
)

CSV_FIELDS = (
    "device", "cuda_device_name", "cpu_threads", "torch_version", "checkpoint",
    "depth", "batch_size", "repeat", "fen", "elapsed_sec", "nn_calls",
    "nn_positions", "nodes_visited", "pruned_branches", "best_move", "score",
)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def benchmark_device(
    writer: csv.DictWriter,
    output: TextIO,
    checkpoint: str,
    device: torch.device,
    depths: list[int],
    batch_sizes: list[int],
    repeats: int,
) -> None:
    bot = load_rl_bot(checkpoint, depths[0], batch_sizes[0], device)
    searcher = bot.searcher
    uses_cuda = device.type == "cuda"
    device_info = {
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if uses_cuda else "",
        "cpu_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "checkpoint": checkpoint,
    }
    for batch_size in batch_sizes:
        searcher.batch_size = batch_size
        searcher.search(chess.Board(), depth=1, top_k=0)
    if uses_cuda:
        torch.cuda.synchronize(device)

    batch_counts: list[int] = []

    def record_inference(_model, inputs) -> None:
        batch_counts.append(len(inputs[0]))

    hook = searcher.agent.model.register_forward_pre_hook(record_inference)
    try:
        for depth in depths:
            for repeat in range(1, repeats + 1):
                # Rotate the order so each cap can run at different points in the repeat.
                offset = (repeat - 1) % len(batch_sizes)
                for fen in POSITIONS:
                    board = chess.Board(fen)
                    for batch_size in batch_sizes[offset:] + batch_sizes[:offset]:
                        searcher.batch_size = batch_size
                        batch_counts.clear()
                        start = perf_counter()
                        result = searcher.search(board, depth=depth, top_k=0)
                        if uses_cuda:
                            torch.cuda.synchronize(device)
                        elapsed = perf_counter() - start
                        writer.writerow({
                            **device_info,
                            "depth": depth,
                            "batch_size": batch_size,
                            "repeat": repeat,
                            "fen": fen,
                            "elapsed_sec": f"{elapsed:.6f}",
                            "nn_calls": len(batch_counts),
                            "nn_positions": sum(batch_counts),
                            "nodes_visited": result.nodes_visited,
                            "pruned_branches": result.pruned_branches,
                            "best_move": result.best_move.uci(),
                            "score": result.score,
                        })
                        output.flush()
                print(f"{device} depth={depth} repeat={repeat}/{repeats} complete", flush=True)
    finally:
        hook.remove()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Model checkpoint. Defaults to the latest RL checkpoint.")
    parser.add_argument("--device", choices=("cpu", "cuda", "all"), default="all")
    parser.add_argument("--depths", nargs="+", type=positive_int, default=[2, 3])
    parser.add_argument("--batch-sizes", nargs="+", type=positive_int, default=[1, 8, 16, 32, 512])
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--cpu-threads", type=positive_int, help="Override PyTorch's CPU thread count.")
    parser.add_argument("--output", type=Path, default=Path("search_benchmark.csv"))
    args = parser.parse_args(argv)

    devices = [torch.device("cpu")] if args.device in ("cpu", "all") else []
    if args.device in ("cuda", "all"):
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        elif args.device == "cuda":
            parser.error("CUDA is unavailable in this PyTorch environment")
        else:
            print("CUDA is unavailable. Running the CPU benchmark.", file=sys.stderr)
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)

    try:
        checkpoint = args.checkpoint or find_final_rl()
    except FileNotFoundError as error:
        parser.error(str(error))
    if not Path(checkpoint).is_file():
        parser.error(f"checkpoint file does not exist: {checkpoint}")
    if args.output.resolve() == Path(checkpoint).resolve():
        parser.error("--output must be different from the checkpoint path")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for device in devices:
            benchmark_device(writer, output, checkpoint, device, args.depths, args.batch_sizes, args.repeats)
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
