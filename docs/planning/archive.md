# Archive
What was planned and is settled: built, or retired. It keeps the reason, so nobody has to find it out again. An item moves
here from the [roadmap](roadmap.md) or the [ideas](ideas.md) in one or two lines, with a link to where the result is. The
changes of every version are in the [changelog](../../CHANGELOG.md).

- [Built](#built)
- [Retired](#retired)

## Built
| Item | Result | Finished |
|---|---|---|
| 1. A published model extended, saved and loaded again | Extensions are networks over the model's own nodes, and a layer can share another's attention and norms. See the [guide](../guides/advanced/extend_a_model.md) | December 2026 |
| 2. Low-rank adapters as nodes | See the [guide](../guides/advanced/low_rank_adapters.md). Sharded networks and quantised layers don't take them yet (item 19) | December 2026 |
| 3. The row copy of the cache | `KVCache.copy_rows`, for several continuations of one context and for beam search | December 2026 |
| 6. Continuous batching timed on a GPU | [Costs no time](../architecture/reports/speed.md#generation) where all sequences fit into one batch, and gains none there | December 2026 |
| 16. Sharded networks tested with NCCL | [All tests pass](../architecture/reports/several_devices.md) on two RTX 4090 | December 2026 |
| Flex attention measured under block masks | [The fastest kernel in every case](../architecture/reports/speed.md#attention-kernels) on an RTX 4090. Item 10 has what's left before it can be the default | December 2026 |

## Retired
**New features for dropout.** Dropout stays supported as it is: the rates, the dropout of the layers and the fallback from
flex attention for a layer with attention dropout in training, with their tests. New work doesn't build on it. Large
language models have mostly given it up in pretraining, and attention dropout above all, since the fastest attention
kernels take none.

**Packed documents with attention dropout.** `scaled_dot_product_attention` on nested tensors with a jagged layout runs a
variable-length kernel with dropout, so causal layers with a document index could have kept attention dropout without a
dense mask. Retired for the reason above: such a layer attends with a dense mask while it trains.
