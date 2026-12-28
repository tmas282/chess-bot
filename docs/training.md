# Value model and training

## Neural network

`ValueViT` maps `(batch, 17, 8, 8)` board tensors to `(batch, 1)` scores. With the default
one-square patch size, a convolution projects the 64 squares into 256-dimensional tokens. The model
prepends a learned classification token, adds learned positional embeddings, and processes all 65
tokens with eight transformer blocks. Each block uses 16 attention heads and a feed-forward network
with one 256-unit hidden layer. A scalar `NoisyLinear` head reads the final classification token.
[Model implementation](../agent/value_vit.py)

The scalar is an unbounded estimate of expected return from White's perspective. Positive scores
favor White and negative scores favor Black. `NoisyLinear` adds learned, resampled parameter noise
during training. During self-play, the value head uses one noise sample per environment for all of
that environment's candidate moves. The transformer feed-forward layers use shared noise. Supervised
training, RL target evaluation, and play use noise-free predictions.
[Noise implementation](../agent/noisy_nn.py) · [Action selection](../agent/value_agent.py)

## Supervised pretraining

The supervised trainer reads Lichess `fen`, `cp`, and `mate` columns from local Parquet shards. It
retains mate-in-one examples with targets `+1` or `−1` and takes a strided sample of positions with
centipawn scores. It maps the sampled scores to `tanh(cp / 543)`. A dataset encodes each FEN on
demand. The trainer uses a seeded 90/10 train/validation split and fits the scalar value with mean
squared error and AdamW. It writes epoch checkpoints and `checkpoint_supervised_final.pt` in
`checkpoints/`. [Supervised trainer](../agent/train_supervised.py)

## Reinforcement learning through self-play

The RL trainer initializes the online model from the final supervised weights when present. It runs
256 games in parallel by default, with a mix of random, scripted, and agent-selected opening moves.
The environment normally gives zero reward until the game ends. A White win gives `+1`, a Black win
gives `−1`, and a draw gives `0`. A game still in progress at the 200-step cutoff is truncated.
[Environment](../agent/environment.py) · [RL trainer](../agent/train_rl.py)

**Policy from value.** The network outputs a position value. The agent turns that value into a move
policy by expanding legal moves one ply, using the terminal reward for a finished game and
`reward + gamma * V(successor)` otherwise. It picks the highest score for White and the lowest for
Black. Noise in the model changes the relative scores during self-play, providing exploration. The
desktop bot uses the same value function with deeper [minimax search](search.md).
[One-ply agent](../agent/value_agent.py)

**Training targets.** The replay buffer links transitions from the same game. In a default four-step
target, it collects up to three observed rewards and uses a one-ply backup when it needs to estimate
the remaining return. In that backup, the deterministic online model selects the move, and a frozen
target model evaluates its successor if it is nonterminal. The online model minimizes mean squared
error against the discounted targets. After each optimizer step, the trainer moves the target
weights a small fraction toward the online weights. [Replay buffer](../agent/buffer.py) ·
[Target computation](../agent/train_rl.py)

## Checkpoints and inference

Checkpoints store the model state, the training counter and loss, and optimizer state when supplied.
Supervised pretraining counts epochs and RL counts updates. RL `--resume` restores the online model,
the update counter, and any saved optimizer state. It initializes a new target model from the online
weights and creates fresh self-play games and an empty replay buffer.
[Checkpoint helpers](../utils.py) · [RL resume path](../agent/train_rl.py)

The desktop app and benchmark load weights into the current `ValueViT` architecture, so the
checkpoint must match its parameter shapes. They put the model in evaluation mode and use its scalar
predictions for search. The default checkpoint is `final.pt`. [Model loader](../play.py) ·
[Setup and training commands](../README.md#train-the-value-model)
