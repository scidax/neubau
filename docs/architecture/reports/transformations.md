# Transformations
How far each transformation of a trained model moves its outputs, and what a short training afterwards, a repair,
recovers. How to use them is in
[transform and grow trained networks](../../guides/advanced/transform_and_grow.md).

## Setup
Language models of 3 layers (`d_model=32`, `d_ff=64`, a vocabulary of 64, learned positions) were trained on a task that
repeats the first half of each sequence. The best possible loss is about 1.941. The pre-norm model reached 1.946 and the
post-norm one 1.949, with logits up to about 13. The models are this small so that all of it runs on a CPU. It was
measured in December 2026, before 0.3.0.

## Results
**Wider layers, deeper pre-norm stacks and mixtures keep the model as it is. Pruning and splitting cost little, and a few
steps make up for it. Other norms and positions need a real repair.**

The change is the largest absolute change of a logit. The steps are optimiser steps on the same task:

| Operation | Exact | Change | Loss after it | Loss after the repair |
|---|---|---:|---:|---|
| Widen `d_ff` from 64 to 128 | yes | 0 | 1.946 | |
| Deepen a pre-norm stack | yes | 0 | 1.946 | |
| Dense to 4 experts, top-2, no capacity limit | yes | 3.8e-6 | 1.946 | |
| The same with gating noise 0.01 | no | 0.339 | 1.946 | |
| Deepen a post-norm stack between layers | no | 0.448 | 1.949 | 1.946 after 30 steps |
| Split an expert of a top-2 mixture | no | 0.57 | 1.944 | 1.943 after 30 steps |
| Prune by weight norm from 64 to 48 | no | 6.28 | 1.948 | 1.942 after 30 steps |
| Prune by weight norm from 64 to 32 | no | 8.96 | 1.960 | 1.944 after 30 steps |
| Post-norm to pre-norm | no | 11.7 | 2.746 | 2.025 after 30 steps, 1.963 after 100 |
| Learned to rotary positions, pre-norm | no | 12.6 | 4.126 | 2.656 after 100 steps, 2.019 after 300 |
| Learned to rotary positions, post-norm | no | 14.8 | 4.196 | 2.291 after 300 steps |

- **Exact** means the same outputs up to rounding at every position that isn't padding
- **A large change of a logit isn't always a large loss.** Pruning half of the hidden units moves single logits by 9 and
  the loss by 0.014
- **Moving the norms** is better than keeping each where it was: `post_norm_to_pre_norm` moves them by half a layer, which
  changed the outputs less and was repaired faster

## Extensions of a model
A model with extensions beside it is stored once. For the small model of the
[integration tests](../../../tests/integration/test_published_model_extensions.py), an extension with two mixtures writes
107,432 bytes of weights with `share_layer=True` and 136,930 with copies of the attention and the norms.

## Not measured yet
How a grown model trains next to one that had its final size from the start, how far a repair brings merged branches, and
how a widened residual stream learns. This is item 15 of the [roadmap](../../planning/roadmap.md).
