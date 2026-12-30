# Plan: Beam search, and a faster choice of the next token

**Status:** done (2026-12-30): every step; the goals met. With `beams`, `generate()` writes on every backend what a plain port of transformers' loop writes on the CPU, the CPU's tokens on the GPUs, and in the zoo, for GPT-2 small and the translator, transformers' tokens in float32 and bfloat16, parting only at near-ties ([step 5](#the-zoo-beside-transformers-step-5)). Without it, the same tokens as before, a token drawn among the 50 best 3.5 to 5.5 times faster on the GPUs ([Measured](#measured-steps-2-to-4)). The open questions stay the owner's. The owner chose this plan on 2026-12-30, from the open questions of [porting PyTorch models](2026-12-25-porting-pytorch-models.md#open-questions) (1, beam search; 7, `generate()`'s top k on the device), and to carry it through. Step 1's measurements moved the sampled token's choice to fast orders on the host and kept the device's top k for beam search's step, where it pays ([Measured](#measured-step-1)). The [decisions](#decisions-proposed) are proposed, and stand until the owner changes them.
**Date:** 2026-12-30
**Related:** [porting PyTorch models](2026-12-25-porting-pytorch-models.md) (open questions 1 and 7; step 10, `topK` and `argSort`; step 13, a model that writes one of several inputs); [the training essentials plan](2026-12-10-training-essentials.md) ("Text generation": `generate()`, the decoding pass, its states); [eager ops](2026-12-28-eager-ops.md) (a Computation, which runs a function of the op builder on tensors where they are); [the first release](../2026-12-14-first-release.md) (GPT-2's example).

## Goal

1. **Beam search.** `model.generate(prompt, { length, beams: 4 })` writes the continuation that transformers' `generate(num_beams=4)` writes, with its `length_penalty` and `early_stopping`. And `decoder.reorder(rows)` moves the rows of a decoder's states, so that a search of one's own can follow its beams.
2. **A faster choice of the next token.** `generate()` no longer sorts the vocabulary's whole row in JavaScript with a comparison function for every token drawn. It takes the old order by faster means: the best by a scan, the k best by a heap, the whole row by a radix sort. The tokens stay the same for the same seed. A prompt's pass reads its last step, selected where the scores are, not every step of the context. Beam search's step takes each row's best candidates on the device.

```js
const best = await model.generate(encode("ROMEO:"), { "length": 32, "beams": 4, "stop": endOfText });
```

**Done when:**

- With `beams`, `generate()` writes on every backend.
    - On the CPU it writes what a port of transformers' algorithm, written plainly in the test, writes from the same decoder's scores, token for token: several prompts, stop tokens, `lengthPenalty` and each `earlyStopping`, a model that writes one of several inputs.
    - On the GPUs it writes the CPU's tokens, on models without near-ties.
    - The zoo's GPT-2 small, with OpenAI's weights, and its translator write transformers' tokens with `num_beams=4`, in float32 and bfloat16, on every backend. They may part only at a near-tie.
- Without `beams`, `generate()` writes the same tokens as before for every option and every seed (`temperature`, `topK`, `topP`, `stop`, `scores`), on every backend. Its errors (a NaN score) are the ones before.
- A token's time and a prompt's time are measured before and after, with GPT-2 small's vocabulary, on every backend: with temperature 0, with `topK` 50, with every token drawn, and with 4 beams.
- `decoder.reorder(rows)` gives, on every backend and in sections, what feeding the reordered sequences from the start gives.
- The declarations, the documents, the website and the GPT-2 example show it.

## What exists

- **`generate()`** (`src/model/generation/generate.js`) reads each token's scores whole: the decoding step's first output, [batch, 1, tokens], goes to the host (`readOutputs()`, `steps.js`), and `sampleToken()` (`sampling.js`) chooses.
    - With temperature 0, it takes the best by a loop over the row.
    - Otherwise it sorts every token of the row by score, ties by token, with `Array.prototype.sort` and a comparison function, even with `topK` 0 and `topP` 1. A draw is a number between 0 and the kept tokens' mass, walked down that order, so the order is what makes a seed write the same text.
- **A prompt's pass** ("prefill") gives the scores of every step of the context, [batch, context, tokens], and the Stepper reads all of them to take one step's. GPT-2 small at its context of 1,024 reads 206 MB per prompt.
- **The states** are tensors that each decoding step is fed and gives back, kept on the primary's GPU (`stepper.js`). A causal attention's key and value caches, [batch, positions, heads, size], are written by a `select` at the step's position (`src/layers/attention/steps.js`), so each step reads and writes them whole. A recurrent layer's states are [batch, units]. Of a model in sections, they stay on their sections as stand-ins (`src/model/distribution/sections/kept.js`). Of a model that writes one of several inputs, the held inputs ([batch, ...], on the host) and the values held (an encoder's, on the GPU) are kept beside them.
- **`decoder()`** gives the steps without the choice, "for one's own (beam search, output held to a grammar)". A beam search must move rows of the states to the beams it keeps, which a decoder cannot do.
- **The ops:**
    - `topK` and `argTopK` decompose into `argSort` (porting step 10). On the GPUs that is a bitonic network: rows of up to 4,096 positions in workgroup memory, longer ones in blocks merged through scratch memory. On the CPU it is `Array.prototype.sort` with a comparison function.
    - `argMax` gives the first position of the largest (NaN above every number), argSort's order.
    - Also there: `logSoftmax`, `gather` (rows of the first axis), `indexSelect` and `takeAlong`.
    - A Computation (`src/ops/eager/`) compiles a function of the op builder once per signature, and runs it on tensors where they are: their GPU, or the host's CPU resource.
- **transformers 5.27.1's beam search** (`.venvs/pytorch`, `GenerationMixin._beam_search`, the vectorized one):
    - **Candidates.** Each step takes K = max(2, 1 + the number of end tokens) × beams candidates over beams × tokens: `log_softmax` of the logits in float32, plus each beam's running score, by `torch.topk`.
    - **Starting scores.** The running scores start at 0 for the first beam and -1e9 for the others.
    - **Finishing.** Only the first `beams` of the K may finish: those that end with an end token, or all of them at the last length. A finished score is the candidate's divided by `generated_length ** length_penalty`, the end token counted. Finished sequences go into a set of the `beams` best.
    - **Running beams.** The next running beams are the best `beams` of the K, those that finished set to -1e9 below.
    - **The cache.** It is reordered by the running beams' sources every step (`_reorder_cache`).
    - **The end.** The loop ends where no running beam can beat the worst finished one (`early_stopping` False, a heuristic of the current length; `"never"` of the longest length where `length_penalty` > 0; True as soon as `beams` have finished), or where every candidate ends.
    - **The result.** It is the best finished sequence, which holds its end token.
    - Every score is float32; the length penalty divides in float32.

## Measured (step 1)

`tests/bench/inference/generate-tokens.mjs` on 2026-12-30: an RTX 3090, Node 26.13, 8 CPU threads; GPT-2's vocabulary (50,257), a context of 256, a prompt of 32 tokens; GPT-2 small's port and a model of two blocks of width 64 ("tiny"), at made-up weights. Medians in milliseconds.

A token and a prompt of `generate()`, GPT-2 small, every backend in one process:

| | js | wasm | webgpu | vulkan | cuda |
|---|---|---|---|---|---|
| a token, temperature 0 | 98.9 | 57.7 | 4.49 | 2.61 | 3.01 |
| a token, `topK` 50 | 110.1 | 66.9 | 15.1 | 13.2 | 13.5 |
| a token, every token drawn | 111.0 | 73.3 | 18.2 | 15.6 | 16.1 |
| a decoder's step, its scores read | 100.0 | 58.2 | 4.12 | 2.26 | 2.69 |
| the prompt and its first token, temperature 0 | 1,912 | 908 | 20.5 | 17.8 | 16.1 |

The host's choice on a row (`sampleToken()`): 0.5 with temperature 0, 11.0 with `topK` 50, 12.0 with every token drawn. The tiny model's token takes 0.85 to 1.35 with temperature 0 on the GPUs and 11.5 to 13.1 drawn.

Apart from a model, each backend in a process of its own, results read to the host:

| | js | wasm | webgpu | vulkan | cuda |
|---|---|---|---|---|---|
| a row of scores read | 0.05 | 0.04 | 0.16 | 0.11 | 0.10 |
| its `argMax` and score | 0.11 | 0.16 | 4.31 | 8.20 | 3.77 |
| its `topK` 50 and `argTopK` | 11.0 | 10.8 | 0.70 | 0.82 | 0.26 |
| its `argSort` and `sort` | 11.3 | 11.2 | 0.87 | 0.95 | 0.40 |
| 4 rows read | 0.16 | 0.16 | 0.32 | 0.27 | 0.22 |
| 4 rows: the 8 best of `logSoftmax` plus a score | 15.1 | 15.1 | 0.87 | 1.05 | 0.37 |
| a prompt's scores [1, 256, 50,257] read | 9.03 | 8.25 | 13.0 | 13.8 | 10.7 |
| its last step selected (`indexSelect`) and read | 0.20 | 4.97 | 0.28 | 0.23 | 0.21 |

At a context of 1,024, a prompt's scores take 41 to 50 to read on the GPUs, and its last step 0.2 to 0.35. On the host, by a script of the same row: `Array.prototype.sort` with the comparison function orders it in 10.1; an LSD radix sort of the scores' float32 bits gives the same order in 0.8; a binary heap gives the 50 best in 0.16; a scan gives the best in 0.03; 4 rows' log-sum-exp and their 8 best take 1.9.

## Measured (steps 2 to 4)

The same benchmark after steps 2 to 4, on 2026-12-30, the same machine and settings, every backend in one process as before (3 runs). GPT-2 small:

| | js | wasm | webgpu | vulkan | cuda |
|---|---|---|---|---|---|
| a token, temperature 0 | 100.2 | 57.8 | 4.13 | 2.23 | 2.41 |
| a token, `topK` 50 | 99.3 | 58.2 | 4.34 | 2.42 | 2.62 |
| a token, every token drawn | 104.4 | 65.2 | 8.43 | 6.27 | 6.51 |
| a token, 4 beams | 187.5 | 114.5 | 6.21 | 4.87 | 5.58 |
| a decoder's step, its scores read | 100.6 | 58.3 | 4.15 | 2.22 | 2.41 |
| the prompt and its first token, temperature 0 | 1,938 | 903 | 7.33 | 9.52 | 6.40 |
| the prompt and its first token, 4 beams | 1,908 | 918 | 7.95 | 6.35 | 8.58 |

A token drawn among the 50 best now costs a decoder's step and 0.2 more on the GPUs, where it cost 11 more: 3.5 to 5.5 times faster; every token drawn, 2.2 to 2.5 times. The host's choice takes 0.13 with temperature 0 (from 0.5), 0.30 with `topK` 50 (from 11.0), 4.0 to 4.4 with every token drawn (from 12.0), of which the radix sort is 0.8 and the rest the old arithmetic's weights of every token. The prompt's first token comes 10 to 13 sooner on the GPUs (its last step read alone); `vulkan`'s 9.52 with temperature 0 is its first case of the run, the same prompt with `topK` 50 taking 6.15. A token of 4 beams costs 1.9 to 2.6 times a token of one on the GPUs: four rows' step, the beams' step (0.4 to 0.8), and the reorder of the caches. Apart from a model, on the CPU: `topK` 50 of a row takes 0.23 on `"js"` and 0.26 on `"wasm"` (from 11.0 and 10.8), and the beam step's 4 rows 3.0 (from 15.1), on the heap of the "js" kernel of `argTopK`.

What they decide:

1. **A drawn token's time is the host's sort:** 11 to 12 of its 13 to 18 on a GPU. Reading the row takes 0.1 to 0.16.
2. **The device's choice does not pay for a row.** Its top 50 takes 0.26 to 0.82 with the read: a bitonic network over 65,536 places, and one more submission. The row's read and a heap on the host take 0.26 to 0.32. Its `argMax` walks the row in one invocation, 3.8 to 8.2. So the token is chosen on the host, from its row, by faster orders that are the old one. This also decides the third case: the whole row is ordered on the host, by the radix sort.
3. **A prompt's read of every step is the next cost:** 10.7 to 13.8 at a context of 256, against 0.2 to 0.3 for its last step selected on the device. On the host, the copy of the whole result is 9 of it.
4. **A beam step's top of the rows pays on the device:** 0.37 to 1.05 with the read, against 0.22 to 0.32 for reading 4 rows plus 1.9 of log-sum-exp and heaps on the host. On the CPU the same Computation takes 15, since `argSort` there is the reference's sort with a comparison function. A "js" kernel of `argTopK`, a heap of the k best, makes it about 2, and every model's `topK` on the CPU faster.

## The zoo beside transformers (step 5)

On 2026-12-30, `tests/zoo/gpt2.test.js` and `tests/zoo/translation.test.js` with a beam search of 4 beside transformers': GPT-2 small with OpenAI's weights at the zoo's prompt (16 tokens, ended by `<|endoftext|>`), and the translator at PyTorch's initialization on its first source (10 tokens after BOS, ended by EOS).

- **The PyTorch side** (`tests/zoo/python/beams.py`) runs the loop of transformers' `_beam_search`, each decision by transformers' own helpers (`_get_top_k_continuations`, `_get_running_beams_for_next_iteration`, `_update_finished_beams`, `_check_early_stop_heuristic`, `_beam_search_has_unfinished_sequences`), the model run on the whole beams each step. For GPT-2 it must write what `generate(num_beams=4)` writes, and does; for the translator, which `generate()` does not take, it is transformers' search. It records the reference's search (float64 on the CPU, its scores in float32 as transformers takes them): after each step, the running beams and the finished candidates, and the margin of the step's closest decision, as a difference of two sums of log-probabilities. The decisions are which candidates run on, which are offered to the finished ones and which of those are kept, the early stop heuristic, and the final choice.
- **A near-tie told from a fault** (`searchedAgainst()` of `harness/agreement.js`). A search in another arithmetic makes the reference's decisions until one whose margin is within 10 times PyTorch's own error in a candidate's sum (its runs' sums along the reference's finished candidates). Until then its best is one of the reference's running beams or finished candidates after each step. So its tokens may part from the reference's only where such a decision comes no later than the step after the last at which they are one. Our own sums along those candidates (the decoding pass's scores) are compared as the scores are, so the allowance is no larger than our arithmetic needs.
- **float32:** PyTorch's own runs write float64's four candidates exactly (GPT-2's sums 4.6e-5 off on the CPU, 2.7e-4 on CUDA). The reference's closest decision is 0.0085 apart (GPT-2, step 10 of 16), its final choice 2.0. No decision is near, so the tokens must be the same, and they are, on every backend, for both models. Our sums along the candidates are 0.95 to 1.17 times PyTorch's distance for GPT-2, 0.6 to 0.8 times for the translator.
- **bfloat16, GPT-2:** PyTorch's search parts from float64's at the second token, its sums 1.45 off, so every decision is near. Ours writes float64's tokens on `"webgpu"` and `"vulkan"`, and parts as PyTorch's does on `"cuda"`; our sums are 0.64 to 1.05 times PyTorch's distance.
- **bfloat16, the translator:** untrained, its scores nearly flat, the reference's margins 0.0004 to 0.09. PyTorch's search writes float64's tokens; ours parts at the second token on every GPU, at a near-tie. Our best was one of the reference's running beams through 8 of its 10 steps. The reference's decisions at the last two came within 0.056 and 0.0004, and its final choice within 0.076, where PyTorch's sums are 0.014 off and ours 3.0 to 3.4 times as far.
- **The GPT-2 example's prompt** ("Hello, I'm a language model,") writes, with 4 beams, the 24 tokens transformers writes, on `"cuda"` and on `"wasm"`.

## Design

### The choice of the next token

`generate()` chooses on the host, as before, from the scores of the step's row. `sampleToken()` keeps its arithmetic: the weights, the cut of `topP` and the draw, on the same candidates in the same order. What changes is how the order is found (`src/core/order.js`):

- **Temperature 0:** the best by a scan: the first token of the largest score, as before.
- **`topK` k:** the k best by a binary heap, then those k in order: best first, ties by token.
- **Every token drawn (`topK` 0):** the whole row by an LSD radix sort of the scores' float32 bits, which is stable, so ties stay in token order. A row whose numbers are not all float32s, a float64 model's, falls back to the comparison function.

The order is `argSort`'s and the old function's: -0 and +0 equal, ties by token. A NaN is the error it was, found by the pass that checks the row before ordering.

Two cases needed the old order's argument:

- **The best score is infinite.** The old function made every other score -Infinity before sorting; the new one orders the scores as they are. The tokens after those of the best score have weight 0 either way, and a draw never reaches them: `random.uniform()` is below 1, so the walk ends within the tokens of weight 1.
- **`scores: "probabilities"`.** The order is the probabilities' own. `Math.log` is strictly increasing on distinct float32 numbers, so it is their logarithms' order too, and the logarithm is taken of the candidates alone.

**A prompt's last step** is selected where the scores are, before the read. On a GPU it is a Computation of `indexSelect` along the steps, with the position a number cast to int32, so it compiles once per shape. On the host the step is read from the tensor's values, without copying the rest.

**A "js" kernel of `argTopK`** takes the k best by the same heap, the reference's positions for the dtypes it takes. `"wasm"` inherits it. It is what makes beam search's step, and any model's `topK`, fast on the CPU.

### Rows of the states

`decoder.reorder(rows)` and the Stepper's `reorder(rows)` take, as row i of every state from then on, row `rows[i]` of the state before. The batch becomes `rows.length`, so rows can repeat and drop. One Computation per resource gathers all of its states, with `gather` along the first axis. The held inputs, the values held and the steps kept for a full context's restart are reordered with them. In sections each state is reordered on its section (`kept.js`). Rows in their order cost nothing.

### Beam search

`generate(prompt, { length, beams, lengthPenalty, earlyStopping, stop })` follows transformers 5.27.1's `_beam_search` (above) with `stop` as the end tokens, and resolves to the best finished sequence of each prompt, without its stop token, as `generate()` writes.

- **The prompt** runs once per prompt, B rows. Its states and its scores are then reordered to B × beams rows, each prompt's row `beams` times. transformers runs the prompt on B × beams rows; the results are the same, and the work is `beams` times less.
- **Each step**, where the scores are (step 1: 0.37 to 1.05 ms on the GPUs for 4 rows, against 2.1 to 2.2 on the host), for each of the B × beams rows: `logSoftmax` of the scores (the logarithm, for `scores: "probabilities"`), plus the row's running score (fed), and the K best of the row (`topK`, `argTopK`). It is a Computation over the step's outputs as the decoding step kept them, so that the scores are not read; on the CPU it runs on the "js" kernel of `argTopK`. The host then merges a prompt's beams × K candidates by score, ties by place in beams × tokens, and keeps K, which is `torch.topk` over beams × tokens. The best K over beams × tokens are among the best K of their own rows, so nothing is lost. Each row's sum is the device's float32 addition, as torch's is.
- **The bookkeeping** is transformers': the running beams, the finished set, the length penalty and the end. Its float32 arithmetic is written on the host through `Math.fround`, which gives float32's sum, product and quotient exactly. Then the running beams' rows are reordered (rows in their order cost nothing), and their tokens are fed.
- **Refused with `beams`:**
    - `temperature`, `topK`, `topP` and `seed`, since nothing is drawn (transformers' beam search without `do_sample` leaves them out);
    - `onToken`, since a beam's tokens are not final until the end (transformers refuses a streamer with beam search).
- **Several prompts** each have their beams, and the loop ends when every prompt's search has, as transformers'.

### Declarations

```ts
interface GenerateOptions<Written> {
    /** Beam search with this many beams, as transformers' num_beams; 1 (the default) draws or takes the best. */
    beams?: number;
    /** A finished sequence's score is its sum of log-probabilities over its length ** lengthPenalty. Default: 1. */
    lengthPenalty?: number;
    /** When the search ends: false (the default), true, or "never", as transformers' early_stopping. */
    earlyStopping?: boolean | "never";
}
interface Decoder {
    /** Row i of every state becomes row rows[i] of what it was; the batch becomes rows.length. */
    reorder(rows: ArrayLike<number>): Promise<void>;
}
```

## Steps

Each step ends with its tests, the documents the change touches (AGENTS.md's "What to update together"), a rebuilt `dist/` where `src/` changed, and a commit to `dev`.

1. **Measure** where a token's time goes in `generate()`. A new benchmark, `tests/bench/inference/generate-tokens.mjs`, in the catalog, times a token and a prompt per backend. It uses GPT-2 small's port (the zoo's, at made-up weights, its vocabulary of 50,257) and a small model of that vocabulary, with temperature 0, `topK` 50 and every token drawn. It times the decoding step, the read and the choice apart. **Done when** the times are in this plan, and they decide the third case of the choice (the row ordered on the device or on the host). Done on 2026-12-30: [Measured](#measured-step-1).
2. **The choice.** `src/core/order.js` (the scan, the heap, the radix sort), `sampleToken()` on it, the prompt's last step selected where the scores are, and the "js" kernel of `argTopK`. **Done when** the drawn tokens are the old function's (a copy of it in the test) on rows made to tie, with -0, NaN, ±Infinity and every option. Also:
    - `generate()` writes as before on `"js"` and `"wasm"` for every option;
    - GPU cases agree with the CPU in Node and in a browser;
    - the kernel gives the reference's positions for every dtype it takes;
    - the benchmark shows what it gained.

    Done on 2026-12-30: `tests/unit/model/sampling.test.js` (the old function beside the new on ten kinds of rows, float32 and float64: 2,560 settings of 8 draws each), `tests/unit/core/order.test.js`, `tests/unit/backends/cpu-top.test.js` (the kernel beside the interpreter in eight dtypes, on `"js"` and `"wasm"`); the GPU cases write the CPU's tokens on every backend, in Node and in a browser; [Measured](#measured-steps-2-to-4).
3. **Rows.** `decoder.reorder()` and the Stepper's, in sections too. **Done when**, on every backend and in sections, a decoder reordered gives what one fed the reordered sequences gives, for every kind of model of `tests/helpers/generation-models.js` and the translator.

    Done on 2026-12-30 (`tests/unit/model/generation-rows.test.js`, bit for bit on the CPU; `movedScores()` in the GPU cases). The rows go to a GPU as float32 and are cast there, since a WebGL 1 resource holds no int32. A state that stays on another instance (a section on a `"remote"` resource) is refused with a `TypeError`: moving it would need a message of its own. Found on the way and fixed: in sections, what stayed on a section was freed by the graph input it was for, so that one decoder's step freed another's states (decoders of one model could not take turns), and a decoder's last states stayed after it, its model and its resources; each value is now freed by its own stand-in, and what is left with the model (`tests/unit/model/sections-edge-cases.test.js`).
4. **Beam search.** `beams`, `lengthPenalty` and `earlyStopping` in `generate()`, the bookkeeping in a module of its own (`beams.js`). **Done when** it writes, on `"js"` and `"wasm"`, what the test's port of transformers writes, token for token, and on the GPUs the CPU's tokens (GPU cases, in Node and in a browser).

    Done on 2026-12-30: `beams.js` (the search and its step where the scores are) and `books.js` (transformers' books); `tests/unit/model/beams.test.js` writes, for every kind of model, a translator, probabilities and sections, with stop tokens, length penalties of -1.5 to 2 and each `earlyStopping`, what a plain port of transformers' loop writes on the same scores (each beam's sequence fed to a decoder of its own); three changes made to the books on purpose each fail it. The first step runs on the prompt's scores copied to its beams, as transformers' first, so that a vocabulary smaller than K takes the same candidates; a row gives at most the vocabulary's size of them.
5. **The zoo.** GPT-2 small and the translator write with `num_beams=4` beside transformers' `generate()`, in float32 and bfloat16, on every backend (`tests/zoo/python/text.py` and `translation.py`, `harness/runs.js`, `harness/agreement.js`). **Done when** they write transformers' tokens, parting only at a near-tie of the candidates' scores.

    Done on 2026-12-30: [the zoo beside transformers](#the-zoo-beside-transformers-step-5). transformers' search is its own loop over its helpers (`tests/zoo/python/beams.py`), which records the reference's decisions and their margins, so that `searchedAgainst()` tells a near-tie from a fault; our sums along the reference's candidates are a row of their own.
6. **Measure again, and the documents.** The benchmark after the steps, with 4 beams too. The declarations; `docs/architecture/model.md` and `api.md`; the website's generation page; the GPT-2 example's option of beams; AGENTS.md; this plan's record. **Done when** they are written and `npm run test:all` passes.

    Done on 2026-12-30. The benchmark after steps 2 to 4 ([Measured](#measured-steps-2-to-4)) has 4 beams and is the plan's last: steps 5 and 6 changed the zoo, the example and the documents, not the library. The GPT-2 example writes with 4 beams after taking the best each time (`examples/nlp/gpt2/main.mjs`). On `"wasm"`, at a context of 256, a token of 4 beams takes about 240 ms beside 120 for one; on `"cuda"` its 24 tokens take 0.5 s at a context of 1,024. AGENTS.md lists the benchmark, the website's generation page says where another arithmetic may keep another beam, the zoo's plan points to its new comparisons, and the porting plan's open questions 1 and 7 are answered. `GRADWEAVER_STRICT=1 npm run test:all` passes on Node 26.13: 7,747 tests in 380 files, 7,649 passing and 98 skipped, in 56 minutes.

## Decisions (proposed)

1. **transformers 5.27.1's beam search, exactly:** its candidates, its bookkeeping and its defaults (`length_penalty` 1, `early_stopping` False), in float32. A port that compares token for token needs its arithmetic, not an approximation of it.
2. **The token is chosen on the host, from its row; the device selects a prompt's last step and takes beam search's candidates.** Step 1 measured the device's top k of one row at 0.26 to 0.82 ms, against 0.26 to 0.32 for the row's read and a heap on the host. The selection and the beam step are Computations after the decoding step, not part of the decoding pass, which model files save.
3. **The same tokens as before** for every option and seed: the faster orders give the old order, and the host draws with the old arithmetic. No faster sampling that changes the text.
4. **A prompt runs once per prompt** and is copied to its beams, not run on every beam.
5. **The reorder is a gather of its own** after each step, as transformers' `_reorder_cache`, not a part of the decoding pass, which would change saved models.
6. **Not offered with `beams`:** drawing among beams (transformers' `do_sample` with beams), several sequences per prompt (`num_return_sequences`), and `onToken`.

## Open questions

1. **Several sequences per prompt** (`num_return_sequences`), and the finished sequences' scores (`sequences_scores`): a return value of another shape.
2. **Drawing among beams** (beam sampling, transformers' `do_sample` with beams).
3. **The reorder inside the decoding step:** each step already reads and writes every cache whole, through a `select`. A `rows` input gathering the caches there would save the reorder's read and write. It changes the decoding pass of every model that generates, and so model files.
4. **A top-k kernel of its own on the GPUs:** a selection rather than a sort of the whole row, such as a histogram of the scores' bits, then the few above the threshold sorted. The bitonic network's top 50 takes 0.26 to 0.82 ms with the read (step 1), more than the row's read and the host's heap. A selection of some tens of microseconds would move the drawn token's choice to the device.
5. **`argMax` of few long rows** walks each row in one invocation on the GPUs: 3.8 to 8.2 ms for one row of 50,257 (step 1). A workgroup per row, as softmax's "shared" kernels have, would make it a few microseconds. This plan no longer uses it; a greedy loop of one's own through a Computation does.

## Risks

- **Near-ties.** Beam search compares sums of log-probabilities across beams. Another arithmetic than PyTorch's (our GPU kernels, bfloat16) can choose another beam where two candidates are within its rounding. The zoo's comparison has to tell a near-tie from a fault, from the reference's own scores.
- **The reorder's cost.** GPT-2 small's caches are 75 MB a sequence at its full context: with 4 beams, a reorder reads and writes 300 MB per token. That is as much as the decoding step's own `select`, and what transformers does too.
- **A whole row's sort on the device** may cost more than it saves where the GPU is slow at it (WebGL), or on the CPU, whose `argSort` sorts as the host did. Step 1 decided: the row is ordered on the host, and only beam search's step sorts on the device, on the "js" kernel of `argTopK` on the CPU.

## Not in this plan

- Constrained and diverse beam search, and grammars.
- Speculative decoding, and caches shared between beams (paged attention).
- Logits processors (a repetition penalty, banned words, a minimum length).
