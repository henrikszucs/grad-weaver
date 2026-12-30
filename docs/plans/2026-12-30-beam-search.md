# Plan: Beam search, and the next token chosen on the device

**Status:** in progress. The owner chose this plan on 2026-12-30, from the open questions of [porting PyTorch models](done/2026-12-25-porting-pytorch-models.md#open-questions) (1, beam search; 7, `generate()`'s top k on the device), and to carry it through. The [decisions](#decisions-proposed) are proposed, and stand until the owner changes them.
**Date:** 2026-12-30
**Related:** [porting PyTorch models](done/2026-12-25-porting-pytorch-models.md) (open questions 1 and 7; step 10, `topK` and `argSort`; step 13, a model that writes one of several inputs); [the training essentials plan](done/2026-12-10-training-essentials.md) ("Text generation": `generate()`, the decoding pass, its states); [eager ops](done/2026-12-28-eager-ops.md) (a Computation, which runs a function of the op builder on tensors where they are); [the first release](2026-12-14-first-release.md) (GPT-2's example).

## Goal

1. **Beam search.** `model.generate(prompt, { length, beams: 4 })` writes the continuation that transformers' `generate(num_beams=4)` writes, with its `length_penalty` and `early_stopping`. And `decoder.reorder(rows)` moves the rows of a decoder's states, so that a search of one's own can follow its beams.
2. **The next token chosen on the device.** `generate()` reads back what its choice needs instead of the vocabulary's whole row: the best token and its score with temperature 0, the k best with `topK`, the row in its order otherwise. A prompt's pass reads one step, not every step of the context. The tokens stay the same for the same seed. They come faster where the scores are on a GPU, and the host no longer sorts a row of 50,257 scores in JavaScript for every token drawn.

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

## Design

### The choice on the device

After each decoding step, a step of its own chooses on the resource. It is a Computation over the outputs the decoding step kept there (`src/model/generation/choice.js`), compiled once per batch, number of tokens and k. It is not part of the decoding pass, which model files save, and whose k would then be fixed. What it gives depends on the options:

- **Temperature 0:** `argMax` of each row and the score there (`takeAlong`), one token and one score per sequence.
- **`topK` k:** `topK` and `argTopK` of each row, which the program merges into one `argSort`. That gives the k best scores and their tokens, best first, ties by token: the order the host sorted into.
- **`topK` 0, temperature above 0:** `argSort` of each row, descending, and the scores in that order. That is the whole row in the host's order, so that the host draws without sorting. Step 1 measures whether this beats reading the row and sorting it on the host; where it does not, the row is read as before.
- **`scores: "probabilities"`:** besides, the first token whose probability is NaN or below 0, so that the error names the token it names now.
- **A prompt:** `indexSelect` of its last step, before the choice, so that the prompt's pass reads one step.

The host then draws from the candidates in their order, with the arithmetic of `sampleToken()` on the same values: the same token. `sampleToken()` is split into ordering the candidates and drawing among them. The order of `argSort` is the host's: NaN above every number, -0 and +0 equal, ties by position. Where the scores are on the host (a CPU resource, a model in sections, a `"remote"` primary), the same step runs on the host's CPU resource, with the same results.

### Rows of the states

`decoder.reorder(rows)` and the Stepper's `reorder(rows)` take, as row i of every state from then on, row `rows[i]` of the state before. The batch becomes `rows.length`, so rows can repeat and drop. One Computation per resource gathers all of its states, with `gather` along the first axis. The held inputs, the values held and the steps kept for a full context's restart are reordered with them. In sections each state is reordered on its section (`kept.js`). Rows in their order cost nothing.

### Beam search

`generate(prompt, { length, beams, lengthPenalty, earlyStopping, stop })` follows transformers 5.27.1's `_beam_search` (above) with `stop` as the end tokens, and resolves to the best finished sequence of each prompt, without its stop token, as `generate()` writes.

- **The prompt** runs once per prompt, B rows. Its states and its scores are then reordered to B × beams rows, each prompt's row `beams` times. transformers runs the prompt on B × beams rows; the results are the same, and the work is `beams` times less.
- **Each step**, on the device, for each of the B × beams rows: `logSoftmax` of the scores (the logarithm, for `scores: "probabilities"`), plus the row's running score (fed), and the K best of the row (`topK`, `argTopK`). The host then merges a prompt's beams × K candidates by score, ties by place in beams × tokens, and keeps K, which is `torch.topk` over beams × tokens. The best K over beams × tokens are among the best K of their own rows, so nothing is lost. Each row's sum is the device's float32 addition, as torch's is.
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

1. **Measure** where a token's time goes in `generate()`. A new benchmark, `tests/bench/inference/generate-tokens.mjs`, in the catalog, times a token and a prompt per backend. It uses GPT-2 small's port (the zoo's, at made-up weights, its vocabulary of 50,257) and a small model of that vocabulary, with temperature 0, `topK` 50 and every token drawn. It times the decoding step, the read and the choice apart. **Done when** the times are in this plan, and they decide the third case of the choice (the row ordered on the device or on the host).
2. **The choice on the device.** `choice.js`, the split of `sampleToken()`, and the prompt's last step selected on the device. **Done when** the drawn tokens are the old function's on rows made to tie, with -0, NaN, ±Infinity and every option. Also: `generate()` writes as before on `"js"` and `"wasm"` for every option, GPU cases agree with the CPU in Node and in a browser, and the benchmark shows what it gained.
3. **Rows.** `decoder.reorder()` and the Stepper's, in sections too. **Done when**, on every backend and in sections, a decoder reordered gives what one fed the reordered sequences gives, for every kind of model of `tests/helpers/generation-models.js` and the translator.
4. **Beam search.** `beams`, `lengthPenalty` and `earlyStopping` in `generate()`, the bookkeeping in a module of its own (`beams.js`). **Done when** it writes, on `"js"` and `"wasm"`, what the test's port of transformers writes, token for token, and on the GPUs the CPU's tokens (GPU cases, in Node and in a browser).
5. **The zoo.** GPT-2 small and the translator write with `num_beams=4` beside transformers' `generate()`, in float32 and bfloat16, on every backend (`tests/zoo/python/text.py` and `translation.py`, `harness/runs.js`, `harness/agreement.js`). **Done when** they write transformers' tokens, parting only at a near-tie of the candidates' scores.
6. **Measure again, and the documents.** The benchmark after the steps, with 4 beams too. The declarations; `docs/architecture/model.md` and `api.md`; the website's generation page; the GPT-2 example's option of beams; AGENTS.md; this plan's record. **Done when** they are written and `npm run test:all` passes.

## Decisions (proposed)

1. **transformers 5.27.1's beam search, exactly:** its candidates, its bookkeeping and its defaults (`length_penalty` 1, `early_stopping` False), in float32. A port that compares token for token needs its arithmetic, not an approximation of it.
2. **The choice is a step of its own,** a Computation after the decoding step, not part of the decoding pass. The pass is saved in model files, and k changes from call to call. It costs one more small step per token; step 1 measures it.
3. **The same tokens as before** for every option and seed: the device gives the candidates in the host's order, and the host draws with its arithmetic. No faster sampling that changes the text.
4. **A prompt runs once per prompt** and is copied to its beams, not run on every beam.
5. **The reorder is a gather of its own** after each step, as transformers' `_reorder_cache`, not a part of the decoding pass, which would change saved models.
6. **Not offered with `beams`:** drawing among beams (transformers' `do_sample` with beams), several sequences per prompt (`num_return_sequences`), and `onToken`.

## Open questions

1. **Several sequences per prompt** (`num_return_sequences`), and the finished sequences' scores (`sequences_scores`): a return value of another shape.
2. **Drawing among beams** (beam sampling, transformers' `do_sample` with beams).
3. **The reorder inside the decoding step:** each step already reads and writes every cache whole, through a `select`. A `rows` input gathering the caches there would save the reorder's read and write. It changes the decoding pass of every model that generates, and so model files.
4. **A top-k kernel of its own** (a selection rather than a sort of the whole row), if `argSort`'s cost shows in step 1 or 6.

## Risks

- **Near-ties.** Beam search compares sums of log-probabilities across beams. Another arithmetic than PyTorch's (our GPU kernels, bfloat16) can choose another beam where two candidates are within its rounding. The zoo's comparison has to tell a near-tie from a fault, from the reference's own scores.
- **The reorder's cost.** GPT-2 small's caches are 75 MB a sequence at its full context: with 4 beams, a reorder reads and writes 300 MB per token. That is as much as the decoding step's own `select`, and what transformers does too.
- **A whole row's sort on the device** may cost more than it saves where the GPU is slow at it (WebGL), or on the CPU, whose `argSort` sorts as the host did. Step 1 decides where it is used.

## Not in this plan

- Constrained and diverse beam search, and grammars.
- Speculative decoding, and caches shared between beams (paged attention).
- Logits processors (a repetition penalty, banned words, a minimum length).
