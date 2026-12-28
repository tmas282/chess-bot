# Search and inference

## From board to move

1. The Tkinter app snapshots the board with its move history and starts a worker thread. The worker
   calls `MinimaxSearch.search()` with the configured depth and batch size. The defaults are four
   plies and a batch cap of 32. A ply is one move by either side. [Play worker](../play.py) ·
   [Python search wrapper](../agent/search.py)
2. Rust enumerates legal moves in a deterministic order, applies and undoes moves on its own board,
   and runs depth-limited minimax. White maximizes the score and Black minimizes it because all
   values are from White's perspective. At the root, ties keep the first move in search order.
   [Rust search](../engine/search.rs) · [Move ordering](../engine/board.rs)
3. Rust scores wins, losses, and draws from the board state. At the depth limit, it sends
   nonterminal siblings to Python for evaluation in batches capped by the search setting. Each
   parent flushes its own partial batch. After each batch, search can prune the remaining siblings
   if their parent already fails the alpha-beta window. [Leaf evaluation](../engine/search.rs) ·
   [Python callback](../engine/search_python.rs)
4. The Python wrapper puts the model in evaluation mode and disables exploration noise for the
   duration of the search. `ValueIterationAgent.score_tensors()` moves each batch to the selected
   device and evaluates it under `torch.no_grad()`. The wrapper restores the previous model mode and
   noise setting when the call finishes. [Inference wrapper](../agent/search.py) ·
   [Batch scoring](../agent/value_agent.py)
5. The worker returns the best move, score, candidate moves, and search metrics. The Tkinter thread
   reads the result from a queue and applies the move to the live board.
   [Result handling](../play.py)

## Scores and pruning

A White win has reward `+1`, a Black win `−1`, and a draw `0`. If a move reaches a terminal position
on ply `p`, its reward is multiplied by `gamma^(p−1)` because the reward arrives on the move into
that position. A nonterminal leaf on ply `p` uses `gamma^p * V(position)`. The default `gamma` is
`0.99`, so among terminal wins, a sooner win is worth more to the winner.
[Terminal scoring and discounting](../engine/search.rs)

With draw claims enabled, search treats a reached position as drawn when it meets the fifty-move or
threefold repetition threshold. The GUI's board outcome check also detects claims available by
announcing a legal next move. [Board outcomes](../engine/board.rs)

Suppose a two-ply search has found a White move that guarantees `+0.30` after Black responds. That
value is the root's current alpha bound. If a reply to the next White move scores `+0.10`, Black can
hold that branch to at most `+0.10`. The remaining replies cannot make that White move overtake the
current best move, so search can skip them. At the leaf level, the cutoff takes effect after the
current sibling batch finishes. This is how batching trades fewer model calls for potentially
evaluating extra siblings before a cutoff.

The GUI shows up to three moves with scores in White's perspective. Scores for alternatives may be
bounds after pruning, so their displayed order can differ from a ranking obtained by fully
evaluating each move. For performance comparisons, the benchmark measures model calls and evaluated
positions separately. [Root results](../engine/search.rs) ·
[Benchmark](../tests/benchmark_search.py)

See [model and training](training.md) for how the leaf value is learned and
[board representation](architecture.md#board-representation) for the batch layout.
