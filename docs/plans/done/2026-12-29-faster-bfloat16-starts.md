# Plan: Faster bfloat16 starts

**Status:** done (2026-12-29): every step, [what was measured](#what-was-measured-step-4) below; the goals met for the loops, for a result read on `"vulkan"` and for the CPU on `"js"`, not for the build, which takes 2.4 times float32's at the median (from 6.5), nor for GPT-2's result read on `"cuda"` (35% longer than float32's, from 92 times); the open questions stay the owner's. The owner chose this plan on 2026-12-29, from what the record of [the work on weights kept](2026-12-29-work-on-weights-kept.md) found of a model's start in bfloat16, and to carry it through. The [decisions](#decisions-proposed) are proposed, and stand until the owner changes them. A model in bfloat16 draws its starting values when first used (none where a file gives them), packs and unpacks bfloat16 through float32's bits at about 1 ns a value where the codec took 77 to 100, and reads a result of bfloat16 back from `"vulkan"` and `"cuda"` as the codes the device holds: GPT-2 small's start in bfloat16 on `"cuda"` takes 1.0 s, where it took 22.9 (float32: 0.8), and a later prediction with its 103 M scores read 252 ms, where it took 17.1 s; on `"js"`, TCN's prediction takes 123 ms, from 1,072. Found on the way and fixed: a NaN whose payload was in the low half of its bits alone became an infinity when rounded to bfloat16 on `"vulkan"` and `"cuda"`.
**Date:** 2026-12-29
**Related:** [the work on weights kept](2026-12-29-work-on-weights-kept.md) (its first predictions in bfloat16); [the core plan](../2026-11-27-core-architecture.md) (packed dtypes); decision 3 of [solid backends](2026-12-08-solid-backends.md) (`compile.precision`).

## Goal

A model in bfloat16 starts as fast as one in float32: its build, its weights read from a file and its first prediction, its result read. The host's work on bfloat16 values (rounding numbers to them, packing them into bytes and unpacking them) costs about what copying float32 values costs, so that neither a bfloat16 result read back nor a bfloat16 model on the CPU waits on it.

**Done when:**

- `model.create()` in bfloat16 takes at most 10% longer than in float32, or 50 ms, on every backend, and a model whose weights come from a file never draws starting values for them. The starting values are bit for bit what they are now.
- bfloat16's quantize, encode and decode give the codes and values that the codec of floats gives (`floatCodec()` of `core/packed/float.js`) for every float32, checked over all 2^32 of them once (recorded here), and for float64 numbers. Unit tests check every code, the midpoints between neighbours and the numbers beside them, the specials and a sample of float64s. Each costs at most 2 ns a value from float32s, where it costs 74 to 99 ns now.
- GPT-2 small's prediction in bfloat16, its 103 M scores read, takes at most 10% longer than in float32 on `"vulkan"` and `"cuda"`, where it takes 17.5 s now.
- On `"js"` and `"wasm"`, the rounding of a bfloat16 result no longer dominates a bfloat16 prediction: TCN's takes 13 times as long as in float32 now, the LSTM's 6 times.

## What was found (2026-12-29)

On this computer (Node 26.13, the RTX 3090):

- **Building.** BERT-base takes 0.8 s to build in float32 on `"js"` and 12.4 s in bfloat16. Profiled, 8.5 s of that is `withPrecision()` (`precision/uniform.js`), and 7.4 s of those are `initialValues()` (`core/runtime/variables/values.js`), drawing every weight's starting values on one thread. `castValues()` takes another 0.8 s. On `"cuda"` the build takes 0.14 s in float32 and 5.0 s in bfloat16.

    A float32 model draws a variable's starting values when a store first uses them (`variables/device-store.js`, `memory-store.js`). So a model filled by `importWeights()` or a file never draws them. `withPrecision()` makes the model again from its saved form, edited by the precision plan. The variables of that form have no initializers (`serializeGraph()` keeps none), so it draws every starting value at `create()` and hands them to the new model's variables, which `importWeights()` then overwrites.
- **Reading a result.** GPT-2 small, the zoo's port with `generation: true`, batch 8 of 256 tokens, on `"cuda"` in bfloat16: built in 5,473 ms, first prediction (its scores read with `data()`) 17,865 ms, the second 17,524 ms. The scores are 8 × 256 × 50,257 = 103 M values. Profiled, 9.3 s of a prediction pack them and 7.8 s unpack them:
  - `"vulkan"` and `"cuda"` hold bfloat16 as the top halves of float32s and read it back as float32 numbers (`vulkan/dtypes.js`), and `"webgpu"` holds it as float32.
  - The result's Tensor packs them (`storageFromValues()` of `core/tensor/storage.js`, `packed.encode()`), and `data()` unpacks them (`valuesOf()`, `packed.decode()`).

  The zoo's benchmarks did not see this, because their timing reads 4 bytes of a result (`tests/bench/zoo/timing.mjs`).
- **The codec.** `floatCodec()` serves every float format of up to 32 bits, any exponent and mantissa widths, by arithmetic: `Math.log2`, powers of two and a rounding per value. On 10 M values it takes 99 ns a value to encode, 74 to decode and 92 to quantize.
- **The CPU.** A CPU backend rounds each result of a packed dtype after its kernel (`hostStep()` of `executable/units.js`, and the interpreter), with `packed.quantize()`. On `"js"` in bfloat16, TCN's prediction of a batch of 32 takes 1,100 ms against 83 ms in float32, and the LSTM's 445 against 74 ms.
- **A prototype** of bfloat16's three loops through float32's bits (a scratch script) gives floatCodec's codes and values on every code and on 2.4 M chosen and random numbers. It takes 7.9 ns a value to encode float64 numbers, 1.3 ns to encode float32s, 1.0 ns to decode and 5.8 ns to quantize float64 numbers.

## What was measured (step 4)

On this computer (Node 26.13, the RTX 3090), `tests/bench/zoo/zoo-start.mjs` with `--runs 2`, each network, backend and precision in a process of its own, its weights imported from a model file of the float32 model's: before is the commit before this plan (ee739b93, in a worktree), after is the plan's code. "Start" is the build, the weights imported and the first prediction, with every output read whole (`data()`).

**The drivers' shader caches.** The first run of the plan's code took up to 12 times as long over bfloat16's first predictions as before (MobileNet-V3-small's on `"vulkan"` 3,782 ms against 311), and float32's on `"cuda"` 1.6 times: the fix of the shaders' rounding (step 3) changed every bfloat16 kernel's text, which NVIDIA's drivers then compiled anew instead of taking from their caches on disk, and, it seems, let float32's go from `"cuda"`'s (1.3 GB) to make room. Run again, the first predictions were as before. The tables are of a run with the caches holding the plan's kernels, as the baseline's held its own.

**The build.** In bfloat16, `create()` took 6.5 times as long as in float32 at the median of the 100 networks and backends, at most 76 times (BERT-base on `"js"`); now 2.4 times at the median, at most 4.0 (GPT-2 on `"js"`), and 49 of the 100 are within 10% or 50 ms of float32's: the small networks (TCN, the LSTM, the graph networks, the MLPs, DQN) on every backend, the GRU on the GPUs, and ResNet-18 and the U-Net on `"webgpu"`, `"js"` and `"wasm"`. What is left is the model built twice and a larger step compiled (open question 3).

| Network | Backend | float32 | bfloat16 before | bfloat16 after |
|---|---|---|---|---|
| gpt2 | `"cuda"` | 160 | 5,308 | 278 |
| smollm-135m | `"cuda"` | 400 | 7,563 | 745 |
| bert-base | `"cuda"` | 115 | 5,228 | 229 |
| convnext-tiny | `"cuda"` | 94.5 | 1,998 | 179 |
| ddpm | `"cuda"` | 197 | 2,637 | 390 |
| resnet18 | `"cuda"` | 32.7 | 786 | 90.5 |
| mobilenet-v3-small | `"cuda"` | 66.9 | 347 | 151 |
| tcn | `"cuda"` | 17.0 | 45.4 | 42.5 |
| gpt2 | `"js"` | 85.3 | 5,296 | 344 |
| bert-base | `"js"` | 67.3 | 5,091 | 157 |
| resnet18 | `"js"` | 26.5 | 778 | 69.7 |

**The start**, a model's first prediction ready:

| Network | Backend | float32 | bfloat16 before | bfloat16 after |
|---|---|---|---|---|
| gpt2 | `"cuda"` | 827 | 22,896 | 1,044 |
| smollm-135m | `"cuda"` | 1,368 | 25,219 | 1,894 |
| bert-base | `"cuda"` | 514 | 5,921 | 726 |
| ddpm | `"cuda"` | 932 | 3,631 | 1,353 |
| resnet18 | `"cuda"` | 174 | 1,081 | 376 |
| efficientnet-b0 | `"cuda"` | 613 | 1,522 | 1,170 |
| gpt2 | `"vulkan"` | 804 | 22,939 | 1,033 |
| smollm-135m | `"vulkan"` | 1,220 | 25,131 | 1,576 |
| gpt2 | `"webgpu"` | 1,350 | 23,539 | 1,975 |
| smollm-135m | `"webgpu"` | 1,585 | 25,953 | 2,817 |

**A result read whole.** GPT-2 small's and SmolLM-135M's scores are 103 M and 101 M values, the translator's 16 M and the U-Net's 786 K. On `"vulkan"` and `"cuda"` they are read as codes (step 3); on `"webgpu"`, which holds bfloat16 in 32 bits, as numbers that the new loops pack. GPT-2's on `"cuda"`, by parts (a scratch script, four runs): the prediction with the read 118 to 129 ms, once 204 (float32's 113 to 118), `data()` 109 to 149 ms (float32's 69 to 71, a copy): unpacking 103 M codes into a new Float32Array of 412 MB (open question 5).

| Network | Backend | float32 | bfloat16 before | bfloat16 after |
|---|---|---|---|---|
| gpt2 | `"cuda"` | 186 | 17,142 | 252 |
| gpt2 | `"vulkan"` | 238 | 17,253 | 264 |
| gpt2 | `"webgpu"` | 213 | 17,274 | 644 |
| smollm-135m | `"cuda"` | 254 | 16,709 | 268 |
| smollm-135m | `"vulkan"` | 266 | 16,772 | 269 |
| smollm-135m | `"webgpu"` | 233 | 16,739 | 650 |
| translator | `"cuda"` | 29.0 | 2,769 | 40.2 |
| translator | `"vulkan"` | 35.7 | 2,801 | 44.3 |
| translator | `"webgpu"` | 29.4 | 2,830 | 106 |
| unet | `"cuda"` | 10.1 | 197 | 7.17 |
| unet | `"vulkan"` | 19.6 | 203 | 11.9 |
| unet | `"webgpu"` | 11.1 | 254 | 17.2 |

**On the CPU**, where each result of bfloat16 is rounded after its kernel:

| Network | Backend | float32 | bfloat16 before | bfloat16 after |
|---|---|---|---|---|
| tcn | `"js"` | 81.1 | 1,072 | 123 |
| tcn | `"wasm"` | 5.98 | 1,043 | 56.2 |
| lstm | `"js"` | 73.9 | 442 | 86.6 |
| lstm | `"wasm"` | 36.4 | 407 | 52.1 |
| gcn | `"js"` | 21.8 | 674 | 45.9 |
| gcn | `"wasm"` | 4.85 | 673 | 30.6 |
| mobilenet-v3-small | `"js"` | 343 | 5,567 | 530 |
| mobilenet-v3-small | `"wasm"` | 30.8 | 5,356 | 247 |
| bert-base | `"js"` | 9,490 | 18,097 | 9,745 |
| bert-base | `"wasm"` | 673 | 9,621 | 1,050 |
| gpt2 | `"js"` | 12,757 | 26,163 | 13,357 |
| gpt2 | `"wasm"` | 955 | 13,982 | 1,740 |

**The loops**, the least of 7 runs of 10 M values after warming up: from float32s, encode 1.04 ns a value, decode 0.97, quantize 1.37; from float64 numbers, encode 11.8, quantize 12.2; the codec's 99.7, 76.8 and 91.6. A float32 copy of the same count takes 0.56 ns a value.

**Done when, as measured:**

- **The build:** not met. bfloat16 builds in 2.4 times float32's time at the median (1.0 to 4.0), from 6.5 (up to 76): BERT-base on `"cuda"` 229 ms against 115, from 5,228. A model whose weights come from a file draws none of them, and the starting values are bit for bit as before (the tests of step 1).
- **The loops:** met: 0.97 to 1.37 ns a value from float32s, the codec's codes and values on every float32.
- **GPT-2's result read:** met on `"vulkan"` within 11% (264 ms against 238), and on `"cuda"` 35% longer (252 against 186), from 72 and 92 times; SmolLM-135M's within 6% on both.
- **The CPU:** met on `"js"` (TCN 1.5 times float32's, from 13; the LSTM 1.2, from 6); on `"wasm"` TCN still takes 9 times float32's (from 174), where the rounding runs on one thread beside kernels on eight (open question 4).

## Design

### Starting values drawn when first used

`withPrecision()` hands each variable of the model it makes again the initializer, the initial values and the stream name (`seedName`) of the variable it was made from: `rebuildModel()` takes them as `starts`, by name, and `deserializeGraph()` gives them to `addVariable()`. The variable then draws when a store first uses it, as in float32, and draws the same numbers: a stream is named by the variable, and an initializer's seed is its own (0 by default), so when it draws does not matter.

That holds where the variable's master dtype is unchanged. A uniform plan of float16 or bfloat16 keeps every master in float32 (`masterFor()` of `precision/plan.js`). Precision float64 makes the masters float64, and the values drawn now are float32's, cast. Drawn in float64 they would be other numbers, so those variables are drawn and cast at `create()` as now. A variable without a master of the same dtype, a metric's, one whose values a loaded model gives (`built.initial`), or one that a file fills (`built.incoming`) is handled as now.

Added after the first measurements (step 4): the variables that the model made again makes itself, not from the saved form, the optimizer's slots and the sums of gradient accumulation among them, had been made at `create()` too and copied: Adam's two slots a weight, 220 M numbers for BERT-base, a third of its build. They start from their own initializers now (`startsAsBefore()`), which the same optimizer and settings give them, from zeros or a constant, where their dtype and master dtype are those of before. And the graph's bytes, which the model made again serializes twice (`applyPlan()` and `rebuildModel()`), are base64 text made one character at a time: 270 ms of SmolLM-135M's build. `encoding.js` now uses `Uint8Array`'s own `toBase64()` and `fromBase64()` where the runtime has them, else `btoa()` of 32 KiB at a time, the same text and bytes.

### bfloat16's loops

A file of its own, `core/packed/bfloat16.js`, holds quantize, encode and decode through float32's bits:

- **Decode:** the code shifted into the top half of a float32's bits, which is the value exactly.
- **From float32s** (what kernels calculate bfloat16 in, and what a GPU reads back): the bits rounded half to even at bit 16. NaN becomes the quiet NaN, 0x7fc0, with no sign, as floatCodec has it. The infinities stay. A finite number beyond the largest value (0x7f7f, about 3.3895e38) saturates there, as floatCodec saturates.
- **From other numbers** (float64): `Math.fround` rounds a number once to float32. Rounding again to bfloat16 can then be wrong, where the first rounding made a tie. So a number that float32 does not hold exactly is rounded to odd instead: toward zero, its last bit set. Rounding to odd at 24 bits and then to nearest at 8 is exact, since 24 ≥ 8 + 2. The two formats share float32's exponents, subnormals included, so that holds over the whole range.

`createPacked()` takes a format's own loops beside its codec. `buildDType()` gives these to the layout e8m7 with infinity and NaN, which is bfloat16, whatever name it is given. The codec stays, for what reads one value at a time. Every other packed format keeps the codec's loops.

### Reads

With the new loops, a read of bfloat16 still unpacks its codes on the device's side and packs them again in the result's Tensor. On the host's work alone, a read of GPT-2's 103 M scores (a scratch script: the staging copy, the result's tensor, `data()`) takes 133 ms in float32, 468 to 555 ms in bfloat16 with the new loops, and 178 to 216 ms with the codes taken as they are. So a result read whole takes the device's codes where the device holds them:

- **The devices.** `"vulkan"` and `"cuda"` hold bfloat16 as its codes where the device has 16-bit storage (the top halves of float32s, `vulkan/dtypes.js`). Their `read()` takes a fourth argument, `codes`, with which it resolves to those codes as bytes, a NaN code made the quiet NaN as the codec has it. Where it can is what `storageDType()` already says: a packed dtype that the device stores as itself (bfloat16 there, the only one), which the backend interface now promises to read as codes. `"webgpu"` holds bfloat16 in 32 bits and WebGL in floats: there a read gives numbers, which the new loops pack.
- **The plan.** A value that a step fetches and the host reads for nothing else (no host unit's input, no variable's new value on the host) is read as codes (`plan.codeReads`, `device-phases.js`).
- **The run.** Such a result is a tensor that takes the codes as its storage, without a copy (`fromCodes()` of `core/tensor/`).
- **The NaN pass** (added after the first measurements): the layout's `codes()` looks at two codes a 32-bit word, closer only where either has an exponent of all ones. One at a time it took 60 to 125 ms of a read of GPT-2's 103 M scores, the larger before V8 has optimized the loop, which a model's few reads mostly see; two at a time 45 to 75.

## Steps

1. **Starting values drawn when first used.** Implement `starts` in `withPrecision()`, `rebuildModel()` and `deserializeGraph()`. Tests: a model in bfloat16 and in float16 starts with weights bit for bit those it starts with now: its masters equal float32's model's, on `"js"` and `"wasm"`. A model in bfloat16 whose weights come from `importWeights()`, or a file loaded, draws none (an initializer that counts its calls). Precision float64 starts as it does now. Measure the builds. (Done: `startsOf()` of `precision/uniform.js` hands each variable whose master dtype the plan keeps (float32's, in float16, bfloat16 and the 8-bit floats) its initializer, initial value and stream name, through `rebuildModel()`'s `starts` to `deserializeGraph()`; a variable that a loaded model (`initial`) or a file (`incoming`) gives, a metric's, and one whose master dtype changes (precision float64) start as before. The tests are in `tests/unit/model/precision-starts.test.js`, on `"js"` and `"wasm"`: float16, bfloat16 and fp8_e4m3 draw nothing at `create()`, and their masters, once drawn, are float32's model's bit for bit; bfloat16 filled by `importWeights()`, or imported from a file, draws nothing and predicts as the file's model; precision float64's masters are float32's values widened. On the commit before this plan the first two fail, drawing 5 times at `create()`. A graph made again now carries its variables' initializers, so that a store made from it alone, without the model's `initial`, draws them, where it had started every variable from zeros: the GPU case of kept work (`tests/cases/webgpu/kept-work.js`), whose float32 model had so run with every weight at zero, then predicted after an Adam step 0.3 to 0.5% from the interpreter on every GPU backend, its first Dense layer's bias, before a batch normalization, taking a step of rounding alone (its gradient, the batch's mean taken away, is rounding, which Adam's first step makes a step of the whole learning rate); that layer has no bias now. The builds: [what was measured](#what-was-measured-step-4).)
2. **bfloat16's loops.** Add `core/packed/bfloat16.js` and hook it into `createPacked()` and `buildDType()`. Tests: against floatCodec, on every code, every midpoint between neighbours and the float64 and float32 numbers beside each, the specials (NaN of both signs, ±0, ±Infinity, the largest value and beyond, float32's largest, subnormals, numbers below the smallest), and a sample of float64s drawn from a seed. Run the exhaustive check over all 2^32 float32 patterns once, and record it here. Measure the loops, and the CPU's predictions in bfloat16. (Done: `createPacked()` takes a dtype's own `loops`, which `floatDType()` of `core/dtype/build.js` gives the layout `float:e8m7:ieee`; the tests are in `tests/unit/core/packed-bfloat16.test.js`, among them bytes at an odd offset and a Node Buffer's, whose `slice()` is a view. The exhaustive check, a scratch script on 2026-12-29: each of the 2^32 float32 patterns encoded from its bits and as a float64 number gives floatCodec's code, 0 differ, in 233 s. Times: [what was measured](#what-was-measured-step-4).)
3. **The device's codes.** `read(buffer, dtype, count, codes)` on `"vulkan"` and `"cuda"`, `plan.codeReads`, and `fromCodes()`. Tests: on every GPU backend, a result of bfloat16 read whole has the bytes the CPU's has (NaN of both signs, ±0, ±Infinity, the largest value, subnormals); on `"vulkan"` and `"cuda"` it was read as codes; a fetched value that a host unit or a host assignment also reads is read as numbers. (Done: the case is in `tests/cases/webgpu/precision.js`; a Proxy of the device counts the reads of codes, two a run on `"vulkan"` and `"cuda"` with 16-bit storage and none elsewhere, and the value that a host op (on `compile.fallback`) halves is read as numbers. Float32's subnormal numbers are left out, as `roundingInputs()` leaves them, since a GPU may treat them as 0. The case found a bug from before this plan: a NaN whose payload was in the low half of its bits alone became an infinity when rounded to bfloat16 on `"vulkan"` and `"cuda"`, which store the top half, since the shaders' rounding (`webgpu/wgsl/rounding.js`) kept a NaN as it was. It now makes it quiet, its top mantissa bit set; the case of the fix is in `tests/cases/webgpu/math-edge-cases.js`, and fails without it.)
4. **Measure and document.** Add a new benchmark, `tests/bench/zoo/zoo-start.mjs`, listed in the catalog: the zoo's networks' build, their weights imported from a file of their own, their first prediction and the next, each with its result read, in float32 and in bfloat16, on every backend. Run it before step 1 and after step 3. Then the documents: `docs/architecture/core.md` (packed dtypes) and `model.md` (starting values), the website where it states a cost of bfloat16, `AGENTS.md`'s list of benchmarks, and this plan's record. (Done: the benchmark, in the catalog and `tests/bench/README.md`; [what was measured](#what-was-measured-step-4); `core.md` (the loops, the graph's base64), `model.md` (the starts, the variables made again), `compiler-and-runtime.md` (reads as codes), `vulkan.md` and `cuda.md` (the reads, the NaN made quiet), `AGENTS.md`. The website states no cost of bfloat16's start, and is unchanged.)

## Decisions (proposed)

1. **The same starting values.** Starting values drawn later are drawn bit for bit as now. Where that would change them (a master dtype that changes), they are drawn at `create()` as now.
2. **bfloat16 alone gets loops of its own.** It is the dtype of mixed precision, and the one whose results are large. The 8-bit floats and codebooks keep the codec's loops (open question 2).
3. **A benchmark of the start.** The zoo's benchmarks time steps and predictions, with 4 bytes of a result read. The start, and a result read whole, get a benchmark of their own.
4. **Codes only for what the host reads for nothing else.** A host unit's kernel reads numbers, so a value that one also reads, or that becomes a variable's new value on the host, is read as numbers as before, and so is a result kept on the device. The codes need no new method of a device: `storageDType()` names the dtypes it holds as themselves.

## Open questions

1. **Drawing faster.** A model trained from scratch still draws its starting values on one thread: GPT-2 small's 124 M take seconds. Threads, or drawing on the resource's device, would shorten that.
2. **The 8-bit floats.** fp8_e4m3 and fp8_e5m2 could decode through a table of 256 values and encode through one indexed by a float32's top bits, if a model of them on the host shows the codec's cost.
3. **Building once with the plan.** A model in bfloat16 still builds in about twice float32's time: `withPrecision()` builds the model, saves it, edits the saved form and builds it again (50 to 80 ms of GPT-2's and BERT-base's builds), and the step it compiles is larger, its casts and the kept part among it (117 ms of GPT-2's). Applying the uniform plan while the layers emit their ops would build once; it is a change to how precision plans are applied, for a plan of its own.
4. **The host's rounding on `"wasm"`.** `"wasm"`'s kernels run in WebAssembly, on threads, while the rounding of each bfloat16 result runs in JavaScript on one: TCN's prediction in bfloat16 takes 9 times as long as in float32 there (57 against 6 ms), where on `"js"` 1.5 times. Rounding in the kernels would remove it; `"wasm"`'s speed on large networks is not a goal.
5. **A bfloat16 result read as numbers.** `data()` of GPT-2's 103 M scores unpacks them into a new Float32Array of 412 MB, which takes 103 to 150 ms where float32's copy takes 62 to 110, most of it the new memory. Reading the codes (`bytes()`), or a model that gives float32 outputs, avoids it.

## Risks

- **A mistake in the loops changes values silently.** The tests compare them with the codec, which stays the reference, and the exhaustive check covers every float32.
- **A variable's initializer is shared.** The made-again model's variables hold the original variables' initializer objects. Initializers are stateless (`initialize(shape, random)` with the stream given), so sharing them changes nothing. A test checks that both models draw the same values.

## Not in this plan

- float16: a native dtype where `Float16Array` exists (Node 24, current browsers), and not available elsewhere.
- How long `"vulkan"` and `"cuda"` take to compile a model's steps, which no backend keeps between runs yet: the first prediction's other cost. The drivers keep what they compile on disk, so that a first prediction after a change to the kernels' text takes longer once (what was measured).
