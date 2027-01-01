# Generation

The loops that extend prompts with a causal network, most of them with a
[key-value cache](key_value_cache.md).

## The loop

`generate` is the loop on top: one eager call for the prompts, then greedy or sampled steps with
temperature, top-k and top-p, a stop token and a token limit, and the per-sequence control that
reinforcement learning with environments needs (see [Sequences that stop and go
on](#sequences-that-stop-and-go-on)). neubau leaves training loops to its users, but a cache must be
driven in a particular way, which this loop shows and tests from end to end; callers who need other
decoding, such as beam search, drive `cache.network` the same way. For the networks the cache
refuses, and contexts longer than a network takes, `generate(..., use_cache=False)` decodes without
one (see [Generation without a cache](#generation-without-a-cache)).

A prompt's call runs every position through the layers, which fills the cache, and gives the loop
the logits after each prompt's last token. Only those are computed: the loop asks the network for
its output at these positions (`Network.outputs_at`, see [Outputs at chosen
positions](networks.md#outputs-at-chosen-positions)), so the final norm and the projection onto
the vocabulary see one position per prompt. The same holds for the prompts that continuous
batching runs in freed rows, for the calls after a sequence took a continuation, and for every
call of decoding without a cache, which runs the whole context for one new token. The calls that
check a draft's tokens read the logits of every position and stay whole calls.

## Continuous batching

A batch of one call per step keeps its rows until its longest sequence ends: a sequence that
stops after its stop token feeds padding from then on, and in reinforcement learning, where many
replies to the same prompts end at very different lengths, most rows of the last steps can be
padding. With more prompts than the cache has rows (`max_batch_size`, or a cache with fewer
rows), `generate` therefore gives a row the next prompt as soon as its sequence stops.

The cache supports this with two operations on rows. `reset(rows=...)` empties some rows: their
lengths become 0, and a paged cache pushes their blocks onto its stack of free blocks (see [The
paged cache](key_value_cache.md#the-paged-cache)). `for_rows(rows)` is a context in which calls of
`cache.network` run for those rows only: their inputs hold one sequence per selected row, positions
and pad masks are those rows', each layer writes its keys and values into those rows of its buffers
or their blocks, attends to them alone, and the last layer advances their lengths alone, with
`index_add_`. The selection lives on the cache, and the cache's methods take it into account where
the layers ask for positions and lengths: `new_positions`, `positions`, `append`, `advance` and
`call_lengths`, the lengths that the flex attention masks read. Calls outside the context run for
all rows exactly as before, so a compiled step's graph does not change.

Each round of the loop chooses a token for every live row and reads the tokens on the host, the
one read per step, where it keeps each sequence and the positions each row holds, and finds the
rows whose sequence stopped. Those rows are reset, the rows that went on take their step in a call
of all rows, in which the new and the idle rows feed padding at their own positions, as stopped
sequences do in a batch of one call, and then the next prompts run together in one call for the
free rows, sliced to the longest of them. Since a row that stopped is emptied before that step,
its padding lands at position 0, and a sequence never needs more than its prompt and
`max_new_tokens - 1` positions, as alone.
The step is the same one-token call of all rows as in `generate`'s batch, so a compiled step serves
it without recompiling. The calls for some rows run as prompts do, eagerly or with the compiled
prompts, whatever their length: a one-token call for one row compiled as a step would compile a
step of another shape. Compiled with dynamic shapes, they take one graph for several rows and one
for a single row, since PyTorch specialises sizes of 1, and one-token prompts are padded to two
tokens so that they share the graph of longer ones.

A paged cache shares its blocks out as the sequences grow. Only real tokens take blocks, so a
sequence holds at most the blocks of its prompt and `max_new_tokens - 1` positions more, and
`draft_tokens` more with a draft. Where the blocks hold all sequences at their longest at once,
nothing can run out, and `generate` takes its one batch, or the loop of continuous batching without
counting blocks. Otherwise it takes this loop with a row for every prompt as well, and counts the
blocks on the host. A row takes the next prompt once the free blocks hold the prompt and the
positions of its next call, one more token, so that a prompt does not start only to stop at once;
and before every call the host checks that the free blocks hold the positions that the call adds,
which it knows from the positions each row holds, without reading the cache. Where they do not, it
preempts the sequence that started last, as vLLM does (Kwon et al., 2023): its row is emptied, its
blocks go back, and it waits ahead of the prompts that have not started. Once the free blocks hold
it, it starts again in a call for its row with its prompt and every token after it, generated and
fed, which gives the logits of its next token as the step it missed would have, and it goes on from
there. It draws its next token from those logits, so with a generator per prompt it draws every
number once, in order, and its tokens are those it gets alone; one generator for all prompts gives
its numbers out in another order, as with continuous batching. The log-probabilities of its tokens
(`return_log_probs`) were kept as it drew them, so starting again neither drops one nor keeps one
twice. Compiled steps, which hand out blocks unchecked, therefore never run out, and an eager call
never refuses. A sequence takes blocks only for the positions it reaches, so one that stops early at
its stop token never holds the blocks of its longest, and a prompt that would not fit at its longest
starts all the same; `generate` raises `ValueError` only for a sequence that alone needs more blocks
than the cache has, when it needs them, or for a prompt that takes more alone. The cost is the
preempted sequence's tokens, computed again; the round that preempts takes in no waiting sequence,
so that a sequence does not start again only to be preempted at once, and the sequence that started
first is never preempted while others run, so it always goes on. On a CPU, 64 prompts of 16 to 48
tokens, whose replies a `stop` ended after 1 to 32 tokens (15.8 on average) of at most 32, in 8 rows
with blocks of 16 positions, took 137 steps of all rows with 24 blocks instead of the 200 that
admitting each sequence at its longest took, and computed 3,098 positions instead of 2,872, 7.9 %
more, those of preempted sequences again; with 16 blocks, 202 steps instead of 310, and 18.4 % more
positions. With 40 blocks, which hold 8 sequences at their longest, nothing was preempted, and both
took 132 steps.

Each sequence is computed as it would be alone, with masks that keep padding and other rows out, so
greedy tokens are those of one batch of all prompts, which the tests check for every layout, paged
or not. Sampling with one generator draws for all rows in every round, idle ones included, so it is
reproducible with a generator but draws other tokens than a batch of all prompts. With a generator
per prompt, each sequence draws its tokens from its own, so sampled tokens are those of one batch of
all prompts too (see [the next section](#sequences-that-stop-and-go-on)).

## Sequences that stop and go on

Reinforcement learning samples many replies at once, each from a generator of its own so that a
run can be repeated whatever the batch, and an agent's episode alternates between the model's turn
and an environment's answer. `generate` takes options for each sequence that serve both:

- `generator` may be a sequence of generators, one per prompt. Each sequence then takes one
  number per token from its prompt's generator, uniform in [0, 1), and its token is the one at
  which the cumulative probabilities pass that number, in decoding with a draft as well. The
  generators may be on the host while the logits are on a GPU: the rows' numbers go to the
  logits' device together, and all rows find their tokens there in one call. Up to 0.3.0 the
  logits of every step moved to the generators' device, where `torch.multinomial` drew for each
  row alone. The sums are taken in
  float64, so that a probability below float32's resolution of the sum keeps its share, and a
  token of probability zero, such as one outside `top_k`, is never drawn: where a device adds up
  in an order that lets the sums rise at such a token, the most likely one takes its place. A
  sequence's tokens then depend only on its prompt and its generator, whatever
  the other prompts, the rows and the order in which rows take prompts, up to rounding of the
  logits, which the tests check for batches, rows from one to more than prompts, paged and
  compiled caches, each prompt alone and the prompts in another order.
- `top_p` samples from the nucleus (Holtzman et al., 2020) after `top_k`: the most likely tokens up
  to and with the first at which their probabilities, after the temperature, add up to `top_p`.
- `max_new_tokens` may be one number per prompt.
- `stop(index, segment)` sees the tokens a sequence generated since its prompt, or since it last
  went on, after each new token, and ends the sequence there if it returns True: a turn can end
  where its text says so.
- `continuation(index, segment)` is called whenever a sequence stops: at the stop token, after its
  `max_new_tokens`, by `stop`, or once its row is full. It returns None to end the sequence, or
  tokens to feed after its last one, such as an environment's answer. The row keeps its
  positions, and in the next step the sequence's last token and those tokens run in a call for
  the rows that take tokens in (`KVCache.for_rows`), the logits of the last of them giving the
  next token, while the other rows take their step as before. A sequence never waits for the
  others' turns, and its context is never computed again.
- `return_log_probs=True` returns the log-probability of each new token as well, under the
  network's distribution at its position: the log-softmax of the logits over `temperature` (1 when
  greedy), before `top_k` and `top_p`, by which objectives such as PPO's weigh a sample against
  the policy that drew it. Each step works it out on the device from the logits it chose from, so
  the one batch still reads nothing more on the host; with a draft it comes from the network's
  logits in the call that checks the proposals. Padding gets 0 and fed tokens NaN, which tells
  them from the generated ones.

The callbacks, numbers of tokens that differ between prompts and, in sampling, generators per prompt
need the tokens on the host, so with any of them, or with fewer rows than prompts, `generate` takes
the loop of continuous batching, which reads them once per step; the one batch without them, also
with `top_p` or `return_log_probs`, reads nothing on the host but whether every sequence has stopped
at a stop token. `max_new_tokens` counts the tokens a sequence generates, not those fed to it, and
`continuation` may not carry on a sequence that has none left, so that the caller decides what
happens at the budget, as at any other stop. The output holds the tokens that follow each prompt,
generated and fed, in order; the caller, who returned the fed ones, knows where they are. Fed tokens
make the positions a sequence needs depend on the callbacks, so `continuation` needs a given cache,
whose `max_len` bounds each sequence: a sequence stops once its row holds `max_len` positions, which
leaves no room for its last token, and tokens that would not fit raise `ValueError`. The step of all
rows runs before the calls for rows that take tokens in, so that a row filled by its tokens never
makes the step overflow, and these calls run together where the longest fits after the fullest of
their rows, and otherwise one per row. In a paged cache the fed tokens take blocks when they run, as
other tokens do, and count in the check before each call, and a sequence preempted after it took
them in starts again with them. A draft takes neither callback: a round adds several tokens at once,
after which a stop could not take back the positions that the draft and the network wrote for the
tokens after it, and the rounds of all rows run together.

On a CPU, 32 episodes of 4 turns, with prompts of 8 to 24 tokens, turns of 4 to 16 tokens and
answers of 4 to 12, in 8 rows of a network of 4 layers, computed 2,456 positions in one call
with `continuation` instead of 6,436 with a call per turn that runs each context again, and took
0.42 instead of 0.45 s at width 64 and 1.00 instead of 1.23 s at width 256, with the same tokens:
small networks spend most of a step outside their layers, and the positions saved count for more
in wider ones.

## Speculative decoding

Each step of `generate` reads all of the network's weights for one token per sequence, and where
reading them takes most of the step, as on a GPU, a step of a few tokens takes about as long.
With a `draft` network, a smaller model with the same inputs and vocabulary, `generate` decodes
speculatively (Leviathan et al., 2023; Chen et al., 2023): the draft proposes `draft_tokens`
tokens per sequence in as many steps, and the network scores the last token it chose and all
proposals in one call of `draft_tokens + 1` tokens. Each sequence keeps the proposals up to the
first one the network rejects and adds the network's own token after them, so a round adds 1 to
`draft_tokens + 1` tokens for one call of the network and `draft_tokens` calls of the draft.

Both networks take the prompts first, and the first new token is the network's. At the start of a
round, the network's cache holds every token but the last one chosen, the pending token. The
draft takes the pending token and proposes `d1`, takes `d1` and proposes `d2`, and so on up to
`dk`, which it does not take in: a step only for that would cost a call of the draft per round.
The network's call takes `[pending, d1, ..., dk]` and gives the logits for `d1` to `dk` and for
the token after `dk`. Greedily, a sequence keeps `d1` to `dj` while each is the network's most
likely token, and adds the network's choice at `j + 1`; these are the tokens that greedy decoding
without a draft chooses. Sampling, `di` stays if `u * q(di) < p(di)` for a uniform `u`, for the
network's probability `p` and the draft's `q` after `temperature`, `top_k` and `top_p`, as long as all
proposals before it stayed; the token after them is drawn from `max(0, p - q)`, normalised, at
the first proposal not kept, or from `p` after the last one. Then each token follows the
network's distribution, whatever the draft proposes. Rows stop at a stop token or their
`max_new_tokens` within a round, and a row that stopped feeds padding, as in a batch of one call.
With a generator per prompt, each row draws its proposals, its uniform numbers and its next token
from its own, and idle rows draw nothing, so that sampled tokens do not depend on the rows.

Both caches then drop the positions of the proposals not kept with `KVCache.truncate`, which sets
the lengths of the sequences. Where the network kept every proposal, the draft's cache lacks
`dk`, so the draft's first call of the next round takes `[dk, pending]` for those rows and
`[pending]` followed by padding for the others, two tokens for all rows, and proposes from the
last real token of each row; in a round where no row lags it takes `[pending]` alone. A compiled
draft cache runs the calls of two tokens as steps of that length too. The positions past the
lengths stay in the buffers until the next calls write over them, and no call reads them
meanwhile, since a new token attends to the positions up to its own. A paged cache keeps the
blocks of those positions for the sequence, which writes them again in the next round. A rolling
buffer has written over positions a shorter sequence needs again, so decoding with a draft needs
caches without rolling buffers, and room for `draft_tokens` positions past the last token kept,
`prompt_len + max_new_tokens + draft_tokens - 1` in all. The draft's calls are steps of one or
two tokens, compiled if its cache compiles. The network's calls of `draft_tokens + 1` tokens for
all rows have a fixed shape too, so `generate` runs them as steps of that length
(`KVCache._steps_of`): compiled, they take a graph of their own beside the one-token step, with
the fixed dispatch, so that a mixture's check is one graph, rather than running eagerly as
prompts do or breaking at every mixture as compiled prompts do.

All rows of a batch take the same rounds, so in one batch of all prompts the row that keeps fewest
proposals sets the pace, and rows whose sequences stopped feed padding meanwhile. With fewer rows
than prompts `generate` batches continuously, as without a draft (see [Continuous
batching](#continuous-batching)): at the end of a round the rows of the sequences that stopped are
emptied in both caches, and before the next round the next prompts run in calls for those rows, in
the network and in the draft, while the rounds' calls of all rows keep their shapes. Whether a row's
draft lags, and its last proposal, belong to the row and start afresh with its prompt; a sequence
whose first token already ends it frees its row before any round. Paged caches count their blocks as
without a draft, in both caches: a round reaches `draft_tokens + 1` positions past the network's
length and `draft_tokens` past the draft's, one more where the draft lags, and the blocks of the
positions a truncation dropped stay with the sequence. The host reads the caches' lengths and blocks
once per round to check that the round fits, and preempts the sequence that started last in both
caches where it does not. A preempted sequence starts again with its prompt and its tokens but the
pending one, in both caches, which then hold what they held before but the draft's lag, so its next
round draws what it would have drawn: no number twice. `DraftStatistics` counts the rounds, the
proposals checked for the rows that were generating and those kept, on the device, read once after
the last round. On a CPU, 64 prompts with replies of 1 to 32 tokens (16.7 on average) and a draft
with noise of 2 % on the weights of a network of 4 layers of width 64, proposing 2 tokens of which
the network kept 57.6 %, took 73 rounds in rows of 8 instead of 165 in batches of 8 prompts, with
17.0 % of the row-rounds idle instead of 63.3 %; with 4 proposals, 64 instead of 149 rounds. The
tests check greedy tokens against `generate` without a draft for several layouts, paged and compiled
caches, fewer rows than prompts and rows that keep different numbers of proposals, and sampled
tokens against the network's exact distribution over three tokens of a vocabulary of 5 with a
chi-square test, with top-k and top-p. On a CPU, a network of 4 layers of width 64 with a copy of
itself as draft generated 48 tokens for 16 prompts in 17 calls instead of 48 with `draft_tokens=2`,
11 with 4 and 7 with 8 (the prompt call included). With noise of 2 % of each weight's standard
deviation added to the draft's weights it took 19, 16 and 12 calls, with 5 % 39, 37 and 37, and with
10 % or more 47 or 48: the draft has to agree with the network for most tokens of every row. These
counts do not depend on the hardware; the time saved does, and was not measured on a GPU here.

## Generation without a cache

`generate(..., use_cache=False)` decodes without a `KVCache`: each step runs the network once over
the sequences that go on, each with its whole context, its prompt and every token after it,
generated and fed, right-padded, and takes the next token from the logits at the context's last
token. That serves what a cache cannot: the networks it refuses (see [Key-value
cache](key_value_cache.md)), and contexts longer than the network takes. A context longer than
`window` keeps its last `window` tokens, which then take positions from 0, so a model with absolute
positions sees each window as it saw the sequences it trained on. `window` defaults to the longest
input the network takes: the length of an `input_ids` input of fixed length, to which every call is
padded, or otherwise the fewest positions its positional encodings hold. A network that takes any
length runs each call padded to its longest context only.

The loop is that of continuous batching without a cache: at most `max_batch_size` sequences per
call, a sequence that stops making room for the next prompt, and `stop_token`, `max_new_tokens`,
`stop`, `continuation` and `return_log_probs` as with a cache, with no `max_len` to bound what a
continuation feeds. Greedily or with a generator per prompt, the tokens are those of a cache up to
rounding while the contexts fit into the window, which the tests check for dense, grouped-query,
rotary, windowed, mixture and population layers; one generator for all prompts draws only for the
sequences in a call, so in another order than a cache's rows. A mixture of experts runs without
its capacity limit, as under a cache, so that a sequence's tokens do not depend on the others in its
call. `generate` runs each call in a block that lifts the limits in its thread alone
(`applying_no_capacity_limits`, a flag of the thread's run state) and changes no mixture's
`capacity_factor`, so other threads, and other networks that share the mixtures, keep their limits
meanwhile. Each new token costs a pass over the whole context instead of one
position per layer, so the cache stays the default.
