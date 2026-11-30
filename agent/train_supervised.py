import glob
import math
import os
import time

import chess
import kagglehub
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from agent.environment import ChessEnvironment
from agent.value_vit import ValueViT
from utils import get_device, save_checkpoint

# =============================================================================
# Hyperparameters
# =============================================================================
BATCH_SIZE = 2048
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
EPOCHS = 5
VAL_SPLIT = 0.1
DATASET_DIR = "dataset"
CHECKPOINT_DIR = "checkpoints"
WIN_REWARD = ChessEnvironment.WIN_REWARD
LICHESS_CP_SCALE = 543.0  # Lichess empirical curve (https://lichess.org/page/accuracy)
MAX_CP_SAMPLES = 3_000_000
DTYPE = torch.bfloat16
DEVICE = get_device()


# =============================================================================
# Data Download & Preprocessing
# =============================================================================
def prepare_dataset(dataset_dir: str = DATASET_DIR) -> str:
    """
    Downloads dataset files directly to the destination folder using kagglehub's
    output_dir argument without needing any manual copy or move operations.
    """
    parquet_pattern = os.path.join(dataset_dir, "*.parquet")
    if glob.glob(parquet_pattern):
        print(f"Dataset already present in ./{dataset_dir}")
        return dataset_dir

    print(f"Downloading dataset directly into ./{dataset_dir} via kagglehub...")
    path = kagglehub.dataset_download(
        "mateuszgrzybpl/lichess-chess-positions-ml-ready-and-deduplicated",
        output_dir=dataset_dir,
    )
    print("Dataset ready at:", path)
    return path


def load_training_data(
    dataset_dir: str = DATASET_DIR,
    max_cp_samples: int = MAX_CP_SAMPLES,
) -> tuple[list[str], list[float]]:
    """
    Scans parquet files shard-by-shard using Polars and loads:
      1. Mate-in-1 positions scaled to +/- WIN_REWARD (+/- 100.0).
      2. Uniformly subsampled non-mate centipawn positions scaled onto [-100, 100]
         via WIN_REWARD * tanh(cp / LICHESS_CP_SCALE).
    """
    parquet_pattern = os.path.join(dataset_dir, "*.parquet")
    parquet_files = sorted(glob.glob(parquet_pattern))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found matching '{parquet_pattern}'")

    print(f"Reading and filtering {len(parquet_files)} shard(s) from '{parquet_pattern}' with Polars...")

    total_cp_rows = (
        sum(
            pl.scan_parquet(path)
            .filter(pl.col("mate").is_null() & pl.col("cp").is_not_null())
            .select(pl.len())
            .collect()
            .item()
            for path in parquet_files
        )
        if max_cp_samples > 0
        else 0
    )
    stride = max(1, math.ceil(total_cp_rows / max_cp_samples)) if (max_cp_samples > 0 and total_cp_rows > 0) else None

    mate_parts: list[pl.DataFrame] = []
    cp_parts: list[pl.DataFrame] = []

    for path in parquet_files:
        mate_part = (
            pl.scan_parquet(path)
            .filter(pl.col("mate").is_in([1, -1]))
            .select([
                pl.col("fen"),
                (pl.col("mate").cast(pl.Float32) * WIN_REWARD).cast(pl.Float32).alias("target"),
            ])
            .collect()
        )
        mate_parts.append(mate_part)

        if stride is not None:
            cp_part = (
                pl.scan_parquet(path)
                .filter(pl.col("mate").is_null() & pl.col("cp").is_not_null())
                .select(["fen", "cp"])
                .gather_every(stride)
                .select([
                    pl.col("fen"),
                    (WIN_REWARD * (pl.col("cp").cast(pl.Float32) / LICHESS_CP_SCALE).tanh())
                    .cast(pl.Float32)
                    .alias("target"),
                ])
                .collect()
            )
            cp_parts.append(cp_part)

    mate_df = pl.concat(mate_parts)
    white_wins = (mate_df["target"] == WIN_REWARD).sum()
    black_wins = (mate_df["target"] == -WIN_REWARD).sum()

    if cp_parts:
        cp_df = pl.concat(cp_parts)
        df = pl.concat([mate_df, cp_df])
        cp_count = len(cp_df)
    else:
        df = mate_df
        cp_count = 0

    total_positions = len(df)
    print(f"Extracted {total_positions:,} training positions:")
    print(f"  Mate-in-1 White wins (+{WIN_REWARD:.0f}): {white_wins:,}")
    print(f"  Mate-in-1 Black wins (-{WIN_REWARD:.0f}): {black_wins:,}")
    print(f"  Sampled non-mate cp positions: {cp_count:,} (from {total_cp_rows:,})")

    fens = df["fen"].to_list()
    targets = df["target"].to_list()
    return fens, targets


class ChessValueDataset(Dataset):
    """
    Dataset converting FEN strings into early-fusion (17, 8, 8) board state tensors
    with White-centric expected value targets.
    """

    def __init__(self, fens: list[str], targets: list[float], dtype: torch.dtype = DTYPE):
        self.fens = fens
        self.targets = targets
        self.dtype = dtype

    def __len__(self) -> int:
        return len(self.fens)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        board = chess.Board(self.fens[idx])
        state_tensor = ChessEnvironment.board_to_tensor(board, device="cpu", dtype=self.dtype)
        target_tensor = torch.tensor([self.targets[idx]], dtype=self.dtype)
        return state_tensor, target_tensor


# =============================================================================
# Training
# =============================================================================
def train():
    print(f"=== Starting Supervised Pretraining on {DEVICE} ({DTYPE}) ===")
    prepare_dataset(DATASET_DIR)
    fens, targets = load_training_data(DATASET_DIR, MAX_CP_SAMPLES)

    full_dataset = ChessValueDataset(fens, targets, dtype=DTYPE)
    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size

    train_set, val_set = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    avg_val_loss = 0.0
    print(f"Dataset split: {train_size:,} train samples | {val_size:,} validation samples")

    model = ValueViT().to(DEVICE).to(DTYPE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_total = 0.0

        for step, (states, targets_batch) in enumerate(train_loader, start=1):
            states = states.to(DEVICE, non_blocking=True)
            targets_batch = targets_batch.to(DEVICE, non_blocking=True)

            model.reset_noise()
            preds = model(states)
            loss = loss_fn(preds, targets_batch)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_total += loss.item()

            if step % 50 == 0 or step == len(train_loader):
                current_avg = train_loss_total / step
                print(
                    f"Epoch [{epoch}/{EPOCHS}] | Step [{step}/{len(train_loader)}] | "
                    f"Train Loss (MSE): {current_avg:.4f}"
                )

        avg_train_loss = train_loss_total / len(train_loader)

        # Validation
        model.eval()
        val_loss_total = 0.0
        with torch.inference_mode():
            for states, targets_batch in val_loader:
                states = states.to(DEVICE, non_blocking=True)
                targets_batch = targets_batch.to(DEVICE, non_blocking=True)
                preds = model(states)
                val_loss_total += loss_fn(preds, targets_batch).item()

        avg_val_loss = val_loss_total / len(val_loader)
        epoch_time = time.perf_counter() - epoch_start

        print(
            f"--- Epoch {epoch} Completed in {epoch_time:.1f}s | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} ---"
        )

        # Save epoch checkpoint
        save_checkpoint(
            episode=epoch,
            value_net=model,
            optimizer=optimizer,
            loss=avg_val_loss,
            save_dir=CHECKPOINT_DIR,
            filename=f"checkpoint_supervised_epoch_{epoch}.pt",
        )

    # Save final pretrained weights
    save_checkpoint(
        episode=EPOCHS,
        value_net=model,
        optimizer=optimizer,
        loss=avg_val_loss,
        save_dir=CHECKPOINT_DIR,
        filename="checkpoint_supervised_final.pt",
    )
    print("Pretraining completed successfully! Final checkpoint saved to checkpoints/checkpoint_supervised_final.pt")


if __name__ == "__main__":
    train()
