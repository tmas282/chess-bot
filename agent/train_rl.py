import argparse
import copy
import os
import time

import torch
from torch import nn

from chess import chess
from agent.buffer import ReplayBuffer
from agent.environment import ChessEnvironment
from agent.value_agent import ValueIterationAgent
from agent.value_vit import ValueViT
from utils import get_device, load_checkpoint, plot_training_metrics, save_checkpoint

# Hyperparameters
# Total transitions collected = TOTAL_UPDATES * ROLLOUT_STEPS_PER_UPDATE * NUM_PARALLEL_GAMES
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.001
GAMMA = 0.99
N_STEP = 4
TARGET_TAU = 0.005
UPDATES_PER_ROLLOUT = 4
EVAL_CHUNK_SIZE = 2048
NUM_PARALLEL_GAMES = 256
REPLAY_BUFFER_CAPACITY = 400_000
MIN_REPLAY_SIZE = 1024
BATCH_SIZE = 128
ROLLOUT_STEPS_PER_UPDATE = 10
TOTAL_UPDATES = 10_000
CHECKPOINT_INTERVAL = 250
LOG_INTERVAL = 10
PRETRAINED_NOISE_STD = 0.2
OPENING_MAX_PLIES = 4
DEVICE = get_device()


def soft_update_target(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """Polyak-averages online network weights into the frozen target network."""
    with torch.no_grad():
        for target_param, online_param in zip(target_net.parameters(), online_net.parameters()):
            target_param.lerp_(online_param, tau)


def compute_double_targets(
    agent: ValueIterationAgent,
    fens: list[str],
    target_model: nn.Module,
) -> torch.Tensor:
    """
    Computes 1-step Double Value Iteration TD targets:
      - Online `agent.model` selects greedy 1-ply action a* (with noise temporarily disabled).
      - Frozen `target_model` evaluates the selected successor s* = T(s, a*).
    """
    boards = [chess.Board(fen) for fen in fens]

    was_training = agent.model.training
    vit_model = agent.model if isinstance(agent.model, ValueViT) else None
    was_noisy = vit_model.mlp_value_func.use_noise if vit_model is not None else False
    try:
        agent.model.eval()
        if vit_model is not None:
            vit_model.set_noise(False)
        evals = agent.evaluate_boards_batch(boards, use_batch_noise=False, claim_draw=False)
    finally:
        if vit_model is not None:
            vit_model.set_noise(was_noisy)
        agent.model.train(was_training)

    targets = torch.zeros((len(fens), 1), device=agent.device, dtype=torch.float32)
    selected_tensors: list[torch.Tensor] = []
    selected_board_indices: list[int] = []

    for b_idx, (board, (moves, scores)) in enumerate(zip(boards, evals)):
        if not moves:
            _, term_r = ChessEnvironment.board_outcome(board, claim_draw=False)
            targets[b_idx, 0] = term_r
            continue

        is_white = board.turn == chess.WHITE
        best_m = int(torch.argmax(scores).item()) if is_white else int(torch.argmin(scores).item())
        board.push(moves[best_m])
        is_term, term_r = ChessEnvironment.board_outcome(board, claim_draw=False)
        if is_term:
            targets[b_idx, 0] = term_r
        else:
            selected_tensors.append(ChessEnvironment.board_to_tensor(board, device="cpu"))
            selected_board_indices.append(b_idx)
        board.pop()

    if selected_tensors:
        target_vals = agent.score_tensors(target_model, selected_tensors)
        for b_idx, t_val in zip(selected_board_indices, target_vals):
            targets[b_idx, 0] = agent.gamma * t_val

    return targets


def train(
    resume_from: str | None = None,
    *,
    max_opening_plies: int = OPENING_MAX_PLIES,
):
    print(f"Initializing ValueViT model on {DEVICE}...")
    value_vit = ValueViT().to(DEVICE)

    optimizer = torch.optim.AdamW(
        value_vit.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    completed_updates = 0
    supervised_checkpoint = os.path.join("checkpoints", "checkpoint_supervised_final.pt")
    if resume_from is not None:
        completed_updates = load_checkpoint(resume_from, value_vit, optimizer, device=DEVICE)
        if completed_updates >= TOTAL_UPDATES:
            print(f"Checkpoint already reached the training limit of {TOTAL_UPDATES} updates.")
            return
        print(f"Resuming at update {completed_updates + 1} of {TOTAL_UPDATES}.")
    elif os.path.isfile(supervised_checkpoint):
        print(f"Loading pretrained supervised weights from: {supervised_checkpoint}")
        load_checkpoint(supervised_checkpoint, value_net=value_vit, device=DEVICE)
        value_vit.reset_sigma(std_init=PRETRAINED_NOISE_STD)
        value_vit.reset_noise()

    # Keep target network permanently in deterministic eval mode without exploration noise
    target_vit = copy.deepcopy(value_vit).to(DEVICE)
    target_vit.eval()
    target_vit.set_noise(False)
    for param in target_vit.parameters():
        param.requires_grad_(False)

    agent = ValueIterationAgent(
        model=value_vit,
        device=DEVICE,
        gamma=GAMMA,
        eval_chunk_size=EVAL_CHUNK_SIZE,
    )

    loss_fn = nn.MSELoss()

    replay_buffer = ReplayBuffer(REPLAY_BUFFER_CAPACITY, NUM_PARALLEL_GAMES, N_STEP, GAMMA)

    envs = [
        ChessEnvironment(device="cpu", max_opening_plies=max_opening_plies)
        for _ in range(NUM_PARALLEL_GAMES)
    ]

    all_rewards = []
    value_losses = []
    white_wins = 0
    black_wins = 0
    draws = 0
    total_games = 0
    update = completed_updates
    loss_val = None

    print(
        f"Starting {NUM_PARALLEL_GAMES} parallel self-play environments for {N_STEP}-step Double Value Iteration "
        f"(MSELoss, {UPDATES_PER_ROLLOUT} updates/rollout, "
        f"batch={BATCH_SIZE}, tau={TARGET_TAU}, max_opening_plies={max_opening_plies})..."
    )
    batch_start_time = time.perf_counter()
    collected_steps = 0

    try:
        for update in range(completed_updates + 1, TOTAL_UPDATES + 1):
            # 1. Self-Play Rollout Phase
            value_vit.train()  # Keep train mode enabled so NoisyLinear samples parameter noise
            for _ in range(ROLLOUT_STEPS_PER_UPDATE):
                pre_states = [env.get_state_tensor() for env in envs]
                pre_fens = [env.board.fen() for env in envs]
                opening_moves = [env.get_opening_move() for env in envs]
                agent_envs = [env for env, move in zip(envs, opening_moves) if move is None]
                agent_moves = iter(agent.select_actions_batch(agent_envs) if agent_envs else ())

                for i, (env, opening_move) in enumerate(zip(envs, opening_moves)):
                    move = next(agent_moves) if opening_move is None else opening_move
                    _, reward, terminated, truncated = env.step(move)
                    replay_buffer.push(
                        env_idx=i,
                        pre_state=pre_states[i],
                        pre_fen=pre_fens[i],
                        reward=reward,
                        next_fen=env.board.fen(),
                        terminated=terminated,
                        truncated=truncated,
                    )
                    collected_steps += 1

                    if terminated or truncated:
                        total_games += 1
                        all_rewards.append(reward)
                        if reward > 0:
                            white_wins += 1
                        elif reward < 0:
                            black_wins += 1
                        else:
                            draws += 1
                        env.reset()

            # 2. Double Value Iteration TD Updates
            if len(replay_buffer) < MIN_REPLAY_SIZE:
                continue

            rollout_loss_sum = 0.0
            for _ in range(UPDATES_PER_ROLLOUT):
                states_batch, targets_batch, boot_fens, boot_idx, boot_gamma = replay_buffer.sample(
                    BATCH_SIZE, DEVICE
                )
                if boot_fens:
                    targets_batch[boot_idx] += boot_gamma * compute_double_targets(
                        agent, boot_fens, target_vit
                    )

                value_vit.train()
                value_vit.reset_noise()
                preds = value_vit(states_batch)
                loss = loss_fn(preds, targets_batch)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(value_vit.parameters(), max_norm=1.0)
                optimizer.step()

                soft_update_target(target_vit, value_vit, TARGET_TAU)
                rollout_loss_sum += float(loss.item())

            loss_val = rollout_loss_sum / UPDATES_PER_ROLLOUT
            value_losses.append(loss_val)

            # Logging
            if update % LOG_INTERVAL == 0:
                elapsed = time.perf_counter() - batch_start_time
                sps = collected_steps / elapsed if elapsed > 0 else 0
                batch_start_time = time.perf_counter()
                collected_steps = 0

                print(
                    f"Update {update:6d} | TD Loss: {loss_val:.4f} | Games: {total_games:4d} "
                    f"(W:{white_wins} B:{black_wins} D:{draws}) | Steps/s: {sps:5.1f} | Buffer: {len(replay_buffer):5d}"
                )

            if update % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(
                    episode=update,
                    value_net=value_vit,
                    optimizer=optimizer,
                    loss=loss_val,
                    save_dir="checkpoints",
                )

    except KeyboardInterrupt:
        print("\n[!] Training stopped via KeyboardInterrupt. Saving checkpoint...")
        save_checkpoint(
            episode=update,
            value_net=value_vit,
            optimizer=optimizer,
            loss=loss_val,
            save_dir="checkpoints",
            filename="checkpoint_interrupted.pt",
        )
    finally:
        print("\nTraining session ended.")
        if len(value_losses) > 0:
            print("Plotting training metrics...")
            try:
                plot_training_metrics(all_rewards, value_losses, save_path="training_curves.png")
            except Exception as e:
                print(f"[ERROR] Failed to generate plot: {e}")
        else:
            print("No updates completed yet, nothing to plot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the chess value model with self-play.")
    parser.add_argument("--resume", metavar="CHECKPOINT", help="Resume from an RL checkpoint.")
    train(resume_from=parser.parse_args().resume)
