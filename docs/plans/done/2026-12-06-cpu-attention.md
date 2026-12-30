# Plan: Attention on the CPU, in register blocks

**Status:** done (2026-12-07), all seven steps. On `"js"`, a `shakespeare` training step takes 752 ms where it took 893 (one thread), and one layer's attention and its gradient 54 ms where they took 109; the `"wasm"` kernels take the same bounds, as fast as before at `shakespeare`'s shapes and up to 12% faster on longer sequences. [The results](#results).
**Date:** 2026-12-06
**Related:** "GPU speed, step 12" in [the core plan](../2026-11-27-core-architecture.md#milestones), which made attention one op with a kernel a head at a time on the CPU; phase 5 of [the WebAssembly plan](2026-11-30-webassembly-backend.md#phases), whose `"wasm"` kernels compute the same products in WebAssembly; `docs/architecture/cpu-backends.md`.

## Goal

Attention and its gradient took a quarter of a `shakespeare` training step on the `"js"` backend ([where the time goes](#where-the-time-goes)). Their loops (`src/backend/js/kernels/attention-heads.js`) kept their sums in memory: a row of results at a time, each multiply-add reading and writing a sum in an array, where the matrix products and convolutions sum blocks of 4 by 4 results in local variables (`blocks.js`, `conv-blocks.js`). They also computed every term of every product, where a causal mask makes half of the terms zeros that change no sum.

Make them as fast as JavaScript allows, with the results unchanged: bit for bit the decompositions' (and so the `"wasm"` kernels'), for every dtype they take, mask and number of threads. Take to the `"wasm"` kernels what applies to them too.

## What existed

- **The op** (`src/ops/definitions/composite/attention.js`): `attention(query, key, value, mask, causal)` on `[batch, length, heads, size]`; its decomposition is the reference. `attentionGrad` (`attention-grad.js`) gives the three gradients in one result and computes the weights again: a score's gradient is w (g · v - g · o), 0 where the pair is hidden. A hidden score is `MASKED` (-1e9). `fusesWell()` keeps the op for float32 and float64 heads of up to 32 numbers (64 for long sequences), on every backend; elsewhere it is lowered, and its gradient rule declines.
- **The `"js"` kernels** (`kernels/attention.js`, `attention-heads.js`): jobs whose units are the heads of the samples, which the device's threads share. For one head, `Heads.compute()` made each step's scores (`dots()`: the head's keys copied as columns, then each query number times a column added to a row of sums), rounded them, applied the mask and the causal mask, and made the weights as `js.softmax.rows` does (`Math.exp` per pair). `attend()` summed the weights times the values; `attendGrad()` computed the scores again, then the products g · v, the scores' gradient, and the query's, key's and value's gradients. Every sum in doubles, from +0, its terms in the decomposition's order, rounded once where the decomposition stores it.
- **The `"wasm"` kernels** (`backend/wasm/kernels/attention*.js`): the same steps, the products in WebAssembly (the block functions of the matrix products: 4 rows by 8 columns of `f64x2` sums), softmax and the scores' gradient in JavaScript, scratch memory per thread. Bit for bit the `"js"` kernels' (`tests/wasm-attention.test.js`, now `tests/cpu-attention.test.js`).

## Where the time goes

Before any change, in WSL on a 12th Gen Intel Core i7-12700KF (20 threads), Node 26.13: a `shakespeare` training step from `npm run bench:compare -- shakespeare --devices cpu --frameworks gradweaver --steps 30 --runs 3 --threads <n>`, and one layer's attention and its gradient from `tests/bench/kernels/cpu-attention.mjs` (step 1). Both layers' together:

| Threads | Backend | A step | Attention, and with its gradient (a layer) | Of a step |
| ---: | --- | ---: | ---: | ---: |
| 1 | `"js"` | 895 ms | 34.2, 109.2 ms | 24% |
| 1 | `"wasm"` | 408 | 16.2, 42.9 | 21% |
| 8 | `"js"` | 169 | 5.8, 19.2 | 23% |
| 8 | `"wasm"` | 82.7 | 3.0, 8.0 | 19% |

The `"js"` kernels were 2.5 times slower than `"wasm"`'s, whose products are already blocks in WebAssembly.

## Design

### The products in register blocks

A head has six products, each a matrix product whose operands are strided views of the inputs. For head h of sample b, with Q, K, V, G (the gradient of the output) and O (the output) the head's rows, S the scores, W the weights and D the scores' gradient, all `[steps][positions]`:

| Product | Result | a (rows × terms) | b (terms × columns) |
| --- | --- | --- | --- |
| scores | S = Q Kᵀ, `[steps][positions]` | Q: rows `heads · keyDim` apart | K read transposed: columns `heads · keyDim` apart |
| output | O = W V, `[steps][valueDim]` | W | V: rows `heads · valueDim` apart |
| g · v | G Vᵀ, `[steps][positions]` | G | V read transposed |
| query's gradient | D K, `[steps][keyDim]` | D | K |
| key's gradient | Dᵀ Q, `[positions][keyDim]` | D read transposed | Q |
| value's gradient | Wᵀ G, `[positions][valueDim]` | W read transposed | G |

Each is what `multiplyBlocks()` (`blocks.js`) computes: element (i, j) is the sum over k of a(i, k) · b(k, j), in doubles, from +0, k ascending, and every operand is read through strides, as it is or transposed. The kernels' loops added each element's terms in that order already, so `multiplyBlocks()` gives the same sums, bit for bit. The results go where the loops put them: the scores and g · v as doubles into the head's arrays (rounded where they are used, as before), the output and the gradients into the result, whose typed array rounds each once as it stores it.

`multiplyBlocks()` needed one thing it lacked: a row stride of the result of its own, since the output's and the gradients' rows are `heads · size` apart, not `columns`. It has an optional `stride` (default `columns`); the matrix products did not change. The key's copy as columns went: a block reads its four keys where they are.

### Terms that are zeros, skipped

With the causal mask, step i sees positions 0 to i: half of a head's pairs are hidden. A hidden pair needs no score and no g · v (its score is `MASKED`, its gradient 0), and its weight and its score's gradient are zeros, as products' terms. Two kinds of bounds:

1. **Pairs never needed.** The scores and g · v of a block of 4 steps from step i stop at position i + 4 (or the last), where the loops stopped at `seen(i)` step by step.
2. **Terms that are ±0.** A sum that starts at +0 is never -0 (in round-to-nearest, x + y is -0 only if both are -0), and adding +0 or -0 to a sum that is not -0 leaves it as it is, NaN and infinities included. So a term that is ±0 can be left out of a sum, wherever it stands, and the sum is the same, bit for bit. A term w · v is ±0 where w is ±0 and v is finite. So four products may skip terms, where the head's other operand holds no NaN or infinity; where it does hold one, every term is added, as before:

| Product | Sum over | Skips the terms where | If finite |
| --- | --- | --- | --- |
| output, O = W V | positions | W is zero | V |
| query's gradient, D K | positions | D is zero | K |
| key's gradient, Dᵀ Q | steps | D is zero | Q |
| value's gradient, Wᵀ G | steps | W is zero | G |

A block's bounds come from the zeros themselves (`termsOf()` in `attention-bounds.js`): for each block of 4 rows of the result, the first and the last term whose factor is not zero in any of the 4; zeros between them are added, which changes nothing either. A weight of a hidden pair is not always zero (a step whose every pair is hidden weighs every position alike), so the bounds are found, not assumed from the mask. The other operand is looked at (`finiteRows()`) only once a block's bounds are narrower than all its terms, so a product with nothing to skip (no mask) pays only the scan of its factors, steps · positions reads next to steps · positions · size multiply-adds.

So under the causal mask, each of the six products computes about `(n + 4) / (2n)` of its terms, 53% at 64 steps, and the rest are not read at all.

### Softmax

Softmax computes as before: `Math.exp` of each pair's score less the step's largest. The reference calls `Math.exp`, whose results differ between JavaScript engines, so a kernel can only call it too, and these exponentials are now the largest cost left (see the results). Two changes were tried:

- **One exponential for the hidden pairs.** Every hidden pair of a step has the same score, `MASKED`, so the same exponential, which could be computed once per step and reused, exactly. It gained 3% (`Math.exp` of about -1e9 returns early), and was not kept: a second path through softmax for 3%.
- **A softmax per dtype** (kept): `attention-softmax.js`, which both backends use, holds `allowedPairs()` (the pairs the masks leave) and a softmax for float32 that calls `Math.fround` itself, and one for float64; the loops had called `round`, a rounding function passed in. V8 inlines a call through a variable only where its heuristics allow: in the bundle (`dist/`), with the products changed and softmax's code not, a `shakespeare` step on `"wasm"` took 450 to 465 ms where it had taken 405, though from the sources it took the same time as before; with a function per dtype, 407.

### Arrays of the dtype

A head's scores, weights and gradients were Float64Arrays, which hold the values of either dtype exactly. With the products in `multiplyBlocks()`, that cost more than it seemed. V8 optimizes a function for the kinds of array it has seen, and `multiplyBlocks()` had seen only the matrix products' arrays, Float32Arrays in a float32 model; attention's Float64Arrays made it slower for every product of a step. From the sources, a `shakespeare` step on `"js"` took 820 ms instead of 862, where the kernel benchmark, which runs attention alone, promised about 100 ms less; with arrays of the dtype, 754.

So the arrays are of the dtype, in both backends. That changes no result: storing a sum into a Float32Array rounds it once, to nearest, as `Math.fround` does, which the decompositions apply where they store a value; the weights and the scores' gradient are float32 values already. `"wasm"`'s are of the dtype too, so that the float32 softmax, which both backends share, sees one kind of array: with Float64Arrays there and Float32Arrays in `"js"`, a process that ran both backends (the benchmarks, the tests, a model on two resources) took 49 ms for a `shakespeare` layer's attention and its gradient on `"wasm"` instead of 43. On `"wasm"` alone they are 2 to 3% faster than Float64Arrays. A process that trains models of both dtypes still shows `multiplyBlocks()` both kinds, as the matrix products always did.

### "wasm"

The `"wasm"` kernels already summed in blocks (4 by 8, two doubles a SIMD value). The bounds apply to them too: `multiply()` (`products.js`) takes a range of rows, and a range of terms is a shift of both operands' addresses and a shorter `inner`, so no new WebAssembly text was needed; the softmax change is in its JavaScript. Three things keep the calls few: the scores and g · v without the causal mask are one call, as before; a call covers 8 rows (`ROWS`, two of the functions' blocks of 4), where the `"js"` kernels bound each block of 4; and runs of rows with the same bounds are one call (all of them without a mask). With 4 rows a call, the calls cost 5% on 8 threads (8.2 ms for a `shakespeare` layer's attention and its gradient, 7.8 before this plan); with 8, 7.7; with 16, no less. The lazy look for NaN and infinities matters most here: it reads the device's memory, whose arrays read slowly from JavaScript once both float dtypes have run (see the WebAssembly plan). Both backends stay bit for bit the decompositions', so each other's.

### Threads

Unchanged: a unit is a head of a sample (256 at `shakespeare`'s shapes). A single long sequence with few heads (prediction of one sample) leaves threads idle; see the open questions.

## Steps

All done, 2026-12-07, after lint, `npm test` and `npm run test:wasm`.

1. **Measure** (done): `tests/bench/kernels/cpu-attention.mjs`, the `"js"` and `"wasm"` kernels of attention and of attention with its gradient at `shakespeare`'s shapes, without the causal mask, at 256 steps and with heads of 32, on given numbers of threads (`--threads 1,8`), median ms per call, the time of a step that only sums an operand taken off. [Where the time goes](#where-the-time-goes).
2. **The products in blocks** (done, `"js"`): `multiplyBlocks()` with `stride`; the six products of `attention-heads.js` through it, the scores and g · v by blocks of 4 steps (`Heads.pairs()`); the keys' copy as columns removed.
3. **Zeros skipped** (done, `"js"`): `attention-bounds.js` (`finiteRows()`, `termsOf()`), and `productOf()` in `attention-heads.js`, which multiplies a block of 4 rows over its bounds.
4. **Softmax** (done): `attention-softmax.js`, a softmax per dtype, and `allowedPairs()`, which both backends use. One exponential per step for the hidden pairs was tried (3%) and not kept.
5. **"wasm"** (done): `multiply()` for a range of rows; `pairs()` and `productOf()` in its `attention-heads.js`, with the same bounds over 8 rows a call, runs of rows with equal bounds as one call.
6. **Arrays of the dtype** (done): a head's arrays in both backends, found when the whole step gained less than the kernels.
7. **Document** (done): `docs/architecture/cpu-backends.md`, `testing-and-tools.md` and the source tree; the core plan (step 12); `tests/bench/README.md` (the tool, and baselines of the step); `AGENTS.md` (the command).

## Results

One layer's attention, and attention with its gradient, ms, `tests/bench/kernels/cpu-attention.mjs` (the median of 15 runs, both backends in one process), before and after:

| Case | `"js"`, 1 thread | `"wasm"`, 1 thread | `"js"`, 8 threads | `"wasm"`, 8 threads |
| --- | ---: | ---: | ---: | ---: |
| `shakespeare` (64 steps, 4 heads of 16, causal) | 34.2, 109.2 → 19.7, 54.3 | 16.2, 42.9 → 16.0, 41.2 | 5.8, 19.2 → 3.4, 11.2 | 3.0, 8.0 → 3.2, 7.9 |
| not causal | 42.2, 133.9 → 28.5, 80.8 | 19.7, 50.2 → 20.7, 52.2 | 7.1, 24.7 → 5.0, 14.4 | 3.5, 9.1 → 3.6, 9.1 |
| 256 steps (batch 16) | 124.8, 430.4 → 68.3, 190.5 | 60.0, 157.6 → 54.8, 139.2 | 21.6, 70.9 → 12.2, 33.4 | 11.1, 28.7 → 9.5, 24.5 |
| heads of 32 (2 heads) | 27.2, 108.3 → 12.8, 39.5 | 10.6, 30.5 → 9.6, 26.7 | 4.8, 17.5 → 2.4, 7.7 | 2.0, 5.4 → 1.7, 4.9 |

What each step gave the `"js"` kernels, at `shakespeare`'s shapes on one thread (attention, with its gradient; each measured with the later steps taken out again): the products in blocks 22.4, 65.8 ms; with the zeros skipped 20.1, 57.5; with the softmax per dtype and arrays of the dtype 19.7, 54.3. Without the causal mask, blocks alone account for most of it (29.6, 85.3).

So `"js"` is 1.7 to 2.7 times as fast with the gradient, and within 1.3 to 1.6 times of `"wasm"` (2.5 to 3.6 times before). `"wasm"` gains 12% where the products weigh most (256 steps, heads of 32), 4% at `shakespeare`'s shapes, and without the causal mask stays within the noise of these runs (4%; its scan for zeros finds none): its products were already blocks in WebAssembly, and what is left is softmax. A profile of the kernels after step 5 (`node --cpu-prof`, `shakespeare`'s shapes, one thread): on `"js"`, the blocks 42% of the time, softmax (mostly `Math.exp`) 29%; on `"wasm"`, softmax 39%, the WebAssembly 18%.

A `shakespeare` training step, ms, from the bundle (`npm run bench:compare -- shakespeare --devices cpu --frameworks gradweaver --steps 30 --runs 3 --threads <n>`; the bundles before and after taking turns, two rounds each, the mean):

| | `"js"`, 1 thread | `"wasm"`, 1 thread | `"js"`, 8 threads | `"wasm"`, 8 threads |
| --- | ---: | ---: | ---: | ---: |
| Before | 893 | 403 | 164 | 82.3 |
| After | 752 (-16%) | 402 | 148 (-10%) | 81.5 |

The same accuracy (26.3%) every time. On `"js"` the step gains 141 ms, more than the 2 × 55 ms the kernels gain alone: what a kernel costs inside a step is not what it costs alone (see [arrays of the dtype](#arrays-of-the-dtype)). `tests/bench/baselines/2026-12-07-wsl-cpu-attention.json` and `-8-threads.json` hold a run of the step after the plan.

## Testing

`tests/cpu-attention.test.js` (was `tests/wasm-attention.test.js`) compares both backends' kernels with the interpreter, bit for bit:

- 120 forms per backend on 1 and on 3 threads: self- and cross-attention, keys and values of other sizes, lengths of 1 and lengths that are not multiples of 4 (leftover rows and columns of a block), masks of every shape that broadcasts (some steps see nothing, so their weights are not zeros), causal or not, float32 and float64, with a NaN and an infinity among the values.
- 36 forms per backend with a NaN or an infinity in a value, a key, a query or a gradient at the last position or step of a head, which the causal mask, a padding mask hiding the last 3 of 12 positions, or both, hide from most steps: there a term that would be left out is not zero, and the bounds must not apply. Without the look for NaN and infinities, these fail on both backends (tried); so do the forms above with a softmax that leaves out a rounding, a causal mask ignored or the scores one position short.
- `shakespeare`'s shapes on 1 and 3 threads, with and without a NaN in a value; and a run on 3 threads until the workers have computed heads.

`tests/compiler.test.js` and `tests/compiler-models.test.js` still check that compiled steps choose the kernels and agree with the interpreter.

## Risks

- **V8 and the blocks.** The 16 local sums of `blocks.js` run fast because V8 keeps them in registers; a block whose operands are strided views reads 8 streams. Step 2 measured 1.7 times as fast as the row loops at `shakespeare`'s shapes, so it held.
- **V8 across kernels** (found, not foreseen): what V8 makes of a function depends on all its callers and on the code around a call, so a kernel measured alone can mislead. The rounding function and the Float64Arrays above showed only in a whole step from the bundle; time the step, from `dist/`, before calling a kernel's change done.
- **Small heads.** Heads of 2 to 8 numbers make short sums, where a block's setup weighs more; the tests cover the leftovers, and heads of 16 and 32 were measured.
- **The exactness argument for ±0** holds for round-to-nearest, which JavaScript and WebAssembly always use; the tests put NaN and infinities where skipped terms would be.

## Decisions

Proposed with the draft and implemented as proposed (2026-12-06):

1. **The same arithmetic, bit for bit:** no change to the op, its decomposition or its results; only which loops compute them, and terms that are ±0 left out.
2. **`multiplyBlocks()` for the products**, not loops of attention's own, so that the products of attention and of the matrix products are one code path.
3. **Bounds found from the zeros**, and used only where the other operand of the head is finite, not assumed from the mask.
4. **No online softmax or tiles of positions** (FlashAttention) on the CPU: a head's scores at `shakespeare`'s shapes are 64 × 64 doubles, 32 KB, which fit in a core's cache; the open questions take up long sequences.

## Open questions

1. **Wider heads on the CPU.** `fusesWell()` was measured on a GPU and decides for every backend; on the CPU the fused kernels may pay at any width, since a head's scores never pass through memory. But the choice is made when the gradient is built, before a backend is known (attention's gradient rule declines where it does not fuse well), so making it per backend means the rule always emitting `attentionGrad` and each backend lowering what it does not take, whose decomposition calculates differently from autodiff of attention's decomposition. Measure first: heads of 64 and 128, fused and lowered, on `"js"` and `"wasm"`.
2. **Long sequences.** A thread holds a head's scores, weights and pairs, steps × positions each: 128 MB of doubles at 4,096 by 4,096. The forward pass needs one step's row at a time; the gradient's key and value sums over the steps could run over tiles of steps in ascending order, so in the same order as now. Neither is needed at the lengths the examples use.
3. **Threads for few heads**: the forward pass in units of a head and a range of steps, whose rows are independent; the gradient's key and value sums run over the steps, so splitting the steps among threads would change their order, and the gradient would need the key and value products in a second pass by positions.
4. **Dropout inside the kernels** ("Next" of step 12 in the core plan): a layer with dropout keeps the decomposition in its training pass, on every backend. **Answered** by [a solid base for the five backends](2026-12-08-solid-backends.md#faster-measured-first) (done 2026-12-09): the op `attentionDropout`, its dropout inside the kernels of the CPU backends and of WebGPU (and of `"vulkan"` and `"cuda"`, which take WebGPU's); WebGL runs it as its parts.
5. **Softmax's exponentials**, now the largest cost of both backends' attention: only an exponential that every engine computes alike could replace `Math.exp`, in the reference too, which would change the results of every softmax.
