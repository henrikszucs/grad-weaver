# Plan: Int8 and int4 weights, trained through their rounding

**Status:** proposed (2026-12-06). The decisions below are proposals until confirmed.
**Date:** 2026-12-06
**Related:** open question 1 of [the precision plan](done/2026-12-01-precision-optimization.md#open-questions), which names this as its next step; "Scaled quantization" in [the core plan](2026-11-27-core-architecture.md#scaled-quantization), whose status line lists training through quantization as not done.

## Goal

A model whose matrices and kernels are int8 or int4 codes with a scale per channel, as a quantized export writes them, and which keeps its accuracy because it was fine-tuned with that rounding in place (quantization-aware training):

```js
const plan = gw.precision.planOf(model);
plan.weights["hidden/kernel"] = "int8";
plan.weights["scores/kernel"] = "int4";
const small = await gw.precision.apply(model, plan);
await small.fit(train, { "epochs": 2 });      // the float32 masters train through the rounding
await small.export(write);                    // codes and scales: what small predicted with
```

Today a model gets integer weights only after training: `export(write, { "quantize": "int4" })` rounds every matrix at once, and the model never sees the rounding, so nothing can win back what it costs. With a scale per channel, int8 usually costs little; int4 has 15 levels per channel, and can cost much more. Step 1 measures how much, on the models this repository trains.

## What exists

- **The ops** (`src/ops/definitions/quantize.js`): `quantize(x, scale, dtype)`, a primitive with no gradient (its result is integer codes); `dequantize(codes, scale)` and `quantizedMatmul`, composite. They run on every backend.
- **Quantized files** (`src/model/quantize.js`): every trained weight of two dimensions or more, in a native float without a master, becomes `<name>/codes` and `<name>/scale`. The scale is one per channel of the last axis, the largest magnitude over 127 or 7 (`quantizeValues`), and each read becomes a `dequantize` of the two. A loaded quantized model trains only its other weights.
- **Precision plans** (`src/precision/`): `planOf`, `apply` (edits the saved graph: a cast after each read of a planned weight, and a master pass), and `suggest` (one copy of the model whose weights are set to their rounded values). A plan rounds values and never changes how an op calculates; float plans train through their casts, whose gradient passes straight through.
- **Master weights**: a variable's `dtype` is what it is used and saved in, and its `masterDType` what it is kept and trained in. The optimizer updates masters (`graph.masterReads`); `evaluate()` and `predict()` with `{ "weights": "master" }` use them unrounded.

What is missing: a rounding to scaled integers that a gradient passes through (`quantize` has none, and gives codes, not values), and a way for a weight to be int8 with a scale while it trains.

## Design

### The op: `fakeQuantize`

`fakeQuantize(x, dtype)` is a composite op. Its input x is a float of two dimensions or more, `dtype` is `"int8"` or `"int4"`, and its result has x's shape and dtype: the values that x's codes stand for. Its decomposition is a reduction and element-wise ops:

1. Per channel of the last axis, the scale is the largest magnitude over all the other axes, divided by the largest code (127 or 7), in x's dtype. NaN is left out of the largest magnitude, and the scale is 1 where it is not a positive finite number (a channel of zeros).
2. The result is `dequantize(quantize(x, scale, dtype), scale)`.

That is `quantizeValues()` followed by a `dequantize`, the same arithmetic: on a CPU, the values a model trains with are bit for bit those its file holds, which a test checks. (A float32 division correctly rounded, as the kernels do it, equals the double division rounded to float32 that `quantizeValues` does.)

- **Gradient: straight through.** The rule returns the incoming gradient, as `cast`'s does. The scale is a statistic of x and is not differentiated, as an observer's is in PyTorch. With the largest magnitude as the scale, no value lies outside the codes' range, so the straight-through estimator that zeroes the gradient outside the range (PyTorch's `fake_quantize_per_channel_affine`) would give the same result.
- **Kernels: none.** It is lowered and fused on every backend: one reduction over each weight, the rest element-wise. That costs a few passes over each planned weight per step, small next to the activations. On a GPU, `quantize` divides to within 2.5 units in the last place, so a code next to a halfway point may differ by one from the host's; results agree within the GPU tolerances, as quantized files do today.
- **Tests**, as AGENTS.md asks for a new op: its rules in `tests/graph.test.js`, and its values in `tests/kernels.test.js` against `quantizeValues` and `dequantize` (ties, saturation, NaN, a channel of zeros, infinities). Its gradient is not the op's derivative (which is zero almost everywhere), so `tests/autodiff.test.js` checks that it equals the incoming gradient instead of running a numerical check.

### A weight in int8

**Proposed:** a variable whose `dtype` is a signed integer and whose `masterDType` is a float is a *scaled weight*: kept and trained in the float, used and saved as codes with a scale per channel of its last axis. This is the master-weights rule as it stands, with one new case: a narrow float's read is followed by a `cast`, a scaled weight's by a `fakeQuantize`.

- **Reads.** The builder's `ops.read()` emits `fakeQuantize` instead of `cast` for a scaled weight, so a custom layer or graph gets one as it gets the cast of a narrow float; with `graph.masterReads`, it reads the master as it is.
- **Saving** (`savedModel()` in `src/model/save.js`). A model file holds the weight as codes, `<name>/codes`, and a scale, `<name>/scale`, made from the master with `quantizeValues` (the scale in the master's dtype). Each `read` and `fakeQuantize` of it in the saved graph becomes reads of the two and a `dequantize`, as `quantizeGraph()` does today. A loaded file is therefore the same model as a quantized export, and it predicts what the trained model predicted, bit for bit on a CPU. A checkpoint (`{ "optimizer": true }`) keeps the graph as it is, with the master, so training resumes exactly.
- **Graph format 5.** Until now, an integer variable with a float master meant a cast (`graph.addVariable` allows it, though no layer makes one). Now it means a scaled weight, so the meaning of saved data changes: raise `GRAPH_FORMAT`.
- **Code that reads a variable's dtype** learns the rule:
    - `tensorsOf()` counts a trained variable with a float master as a weight, so `planOf()` shows "int8".
    - `quantizableWeights()` skips scaled weights, which are codes already; `export({ quantize })` on such a model quantizes its other matrices, as now.
    - The PyTorch export writes the saved form, so it sees a `dequantize`, which it supports (int4 codes are kept in int8).
    - The variable stores, memory counts and remote peers keep the master, as they do now.

*Alternative considered:* the variable stays float32, and only the `fakeQuantize` after its reads makes it int8. That needs no format change, but `planOf()`, saving and checkpoints would each have to find that pattern in a graph, and so would a layer option that later makes int8 weights from the start (open question 3).

### Plans with int8 and int4

A plan may give `"int8"` or `"int4"` to a weight of two dimensions or more, the weights a quantized export quantizes. Activations stay floats, since no kernel reads integer activations (open question 2). So do biases and normalization parameters: with one scale per channel, a vector would have a scale for every value.

`apply()` (`src/precision/edit.js`) does for such a weight what it does for a narrow float:

1. The variable becomes a scaled weight. Its master is the float it was kept in, or float32 if that is narrower, as `masterFor()` decides.
2. Every read of it in the training and inference passes is followed by a `fakeQuantize`, which replaces a narrow float weight's cast.
3. A model whose weights first get masters gets a master pass, whose reads have no `fakeQuantize`, so `evaluate(data, { "weights": "master" })` shows what the rounding costs.
4. The new model starts from the original's values: its masters, unrounded.

`planOf()` of the applied model gives "int8" back, and a later plan can move the weight to int4, to a float, or back to its master's dtype.

Fine-tuning is `fit()` on the new model: the optimizer updates the masters, and the gradient passes through the rounding. "A plan rounds values; it never changes how an op calculates" still holds: the values are now rounded to scaled codes.

### Suggesting

`suggest()` takes `"int8"` and `"int4"` in its `dtypes` option, for weights of two dimensions or more. They are not in the default list, so that existing suggestions stay as they are. A weight's bytes are its codes' bits plus its scales. The copy that measures a plan sets the weight to `quantizeValues` and then `dequantize` of its master, which is `fakeQuantize`'s result bit for bit on a CPU, so every cost the suggestion reports stays the applied plan's.

## Steps

Each step is committed on its own, after lint, `npm test` and `npm run test:wasm`.

1. **Measure first.** On the tutorial classifier of `examples/getting-started/08-smaller-models.mjs` and the `mnist`, `mnist-cnn` and `cifar10-cnn` benchmark models, record the accuracy of the trained model, and of its export with `quantize: "int8"` and `"int4"` after training. The numbers go into this plan, as the baseline that step 5 measures against. If int8 costs nothing measurable, say so: then the case for this plan is int4.
2. **The op and scaled weights**: `fakeQuantize` with its tests; scaled weights in the builder, the variable stores, saving and loading, checkpoints, and graph format 5; `tensorsOf()` and `quantizableWeights()`.
    - Tests: a graph with a scaled weight trains (its master moves, through the straight-through gradient), saves and loads, and the loaded file predicts what the trained model predicted, bit for bit on `"js"` and `"wasm"`.
    - A checkpoint resumes exactly; a file of graph format 4 still loads; a GPU case trains within tolerance.
3. **Plans**: `plan.js` accepts `"int8"` and `"int4"` for weights of two dimensions or more, and `edit.js` applies them; the declarations change (`src/types/precision.d.ts`: `Plan`, `apply`).
    - Tests: an applied plan gives the results of the same model with its weights rounded by hand (a custom layer that calls `dequantize(quantize(...))`), bit for bit, in evaluation, prediction and training.
    - Its export loads and predicts the same; the PyTorch export matches `predict()`; biases, activations and vectors are refused with the names that fit; a GPU case.
4. **Suggesting** with `"int8"` and `"int4"`: `candidates.js` (the bytes, with the scales) and the rounding of the copy's weights. Tests: every cost reported equals the applied plan's measurement, bit for bit, and a weight with one large value per channel stays int8 where int4 would cost too much.
5. **Measure, teach, and document.**
    - Fine-tune the models of step 1 with int8 and int4 plans, and record the accuracy against step 1's.
    - Write a tutorial: a section in `08-smaller-models.mjs`, or `09-integer-weights.mjs` if that grows too long.
    - Update the README, the core plan (the status line of "Scaled quantization"), the precision plan's open question 1 (pointing here), `docs/architecture/model.md` and `api.md`, and `examples/README.md`; then move this plan to `done/`.

## Testing

On `"js"` and `"wasm"`, results are compared bit for bit: with models whose weights a custom layer rounds by hand, with the interpreter, and between a trained model and its loaded file. On a GPU, they are compared within the tolerances the GPU tests use, since a code next to a halfway point may differ by one. Everything also runs in `npm run test:wasm`, and the GPU cases run in Node where there is an adapter and in Chromium on SwiftShader.

## Risks

- **One large value per channel** makes its scale coarse for all the others in that channel, int4 most of all. Learned or clipped scales are the usual remedy (open question 1); step 5 shows whether these models need them.
- **Oscillation.** Late in training, a master near a halfway point can flip between two codes from step to step, as QAT papers report. A smaller learning rate for fine-tuning is the usual advice, which the tutorial gives; step 5 measures it.
- **Cost of a training step:** a reduction and a few element-wise passes per planned weight, and the masters kept beside the rounded values. Both are small next to activations; step 5 reports the time per step.
- **Two forms of a model.** A checkpoint holds masters and `fakeQuantize`; a model file holds codes and `dequantize`. The tests compare both with the trained model, so they cannot drift apart.

## Decisions

Proposed (2026-12-06), to confirm:

1. **Weights only**, int8 and int4, symmetric, with one scale per channel of the last axis taken from the largest magnitude at every step, as `export({ quantize })` takes it, not learned.
2. **Through precision plans** (`plan.weights[name] = "int8"`), with no new namespace or option.
3. **A scaled weight is a variable** with an integer dtype and a float master (graph format 5), not a pattern in the graph.
4. **The gradient passes straight through**, without clipping; with these scales, clipping would change nothing.
5. **The promise:** on a CPU, the fine-tuned model, its file, and a quantized export of the same masters predict the same values, bit for bit.

## Open questions

1. **Learned or clipped scales** for int4: a step size trained with the weights (LSQ), or a scale below the largest magnitude chosen from the values. Either breaks the identity with `quantizeValues`, so the file would store the scale the model trained with.
2. **Integer activations and integer kernels** (speed, not size): `quantizedMatmul` with activations quantized, through a rewrite rule, and kernels that calculate in integers (WGSL's `dot4I8Packed`, the dot products of WebAssembly's relaxed SIMD). A plan of its own.
3. **Layers with int8 weights from the start** (a `dtype` option of `Dense` and `Conv2D`): with the read rule above, `Layer.addVariable` giving such a variable a float32 master is most of it.
4. **Embedding tables**: a scale per row (per token) instead of per channel of the last axis, which a quantized export uses for every weight today.
5. **Other widths and per-block scales**: int2 and int3, and int4 with a scale per block of 32 values, as GGUF's 4-bit formats use (MXFP4 does the same for 4-bit floats).
