# Plan: Int8 and int4 weights, trained through their rounding

**Status:** done (2026-12-06). The decisions are confirmed (2026-12-06). All five steps: [what int8 and int4 cost now](#what-int8-and-int4-cost-now-step-1), `fakeQuantize` with scaled weights, plans with `"int8"` and `"int4"`, suggesting them, and [training through the rounding, measured](#trained-through-the-rounding-step-5), with a tutorial.
**Date:** 2026-12-06
**Related:** open question 1 of [the precision plan](2026-12-01-precision-optimization.md#open-questions), which names this as its next step; "Scaled quantization" in [the core plan](../2026-11-27-core-architecture.md#scaled-quantization), whose status line lists training through quantization as not done.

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

Today a model gets integer weights only after training: `export(write, { "quantize": "int4" })` rounds every matrix at once, and the model never sees the rounding, so nothing can win back what it costs. With a scale per channel, int8 usually costs little; int4 has 15 levels per channel, and can cost much more. Step 1 measured how much on the models this repository trains: int8 at most 0.3 points of accuracy, int4 0.2 or less on the MNIST models and 9 on `cifar10-cnn`.

## What exists

- **The ops** (`src/ops/definitions/quantize.js`): `quantize(x, scale, dtype)`, a primitive with no gradient (its result is integer codes); `dequantize(codes, scale)` and `quantizedMatmul`, composite. They run on every backend.
- **Quantized files** (`src/model/quantize.js`): every trained weight of two dimensions or more, in a native float without a master, becomes `<name>/codes` and `<name>/scale`. The scale is one per channel of the last axis, the largest magnitude over 127 or 7 (`quantizeValues`), and each read becomes a `dequantize` of the two. A loaded quantized model trains only its other weights.
- **Precision plans** (`src/precision/`): `planOf`, `apply` (edits the saved graph: a cast after each read of a planned weight, and a master pass), and `suggest` (one copy of the model whose weights are set to their rounded values). A plan rounds values and never changes how an op calculates; float plans train through their casts, whose gradient passes straight through.
- **Master weights**: a variable's `dtype` is what it is used and saved in, and its `masterDType` what it is kept and trained in. The optimizer updates masters (`graph.masterReads`); `evaluate()` and `predict()` with `{ "weights": "master" }` use them unrounded.

What is missing: a rounding to scaled integers that a gradient passes through (`quantize` has none, and gives codes, not values), and a way for a weight to be int8 with a scale while it trains.

## What int8 and int4 cost now (step 1)

`tests/bench/inference/quantized.mjs` trains a model in float32 on its whole training set, exports it with `quantize: "int8"` and `"int4"`, loads each file again, and measures all three on the whole test set (the tutorial's: its 512 validation samples). "Changed" counts the test samples a file gives another class than the float32 model: a cost that accuracy can hide, since some change for the better. Three models of each, from seeds 0, 1 and 2 (their kernels and the order of their samples), on the CPU (`"wasm"`, 16 threads, WSL), at commit `20a655d`:

```sh
node tests/bench/inference/quantized.mjs --seeds 3 --threads 16
```

| Model | Epochs | float32 | int8: points lost | Changed | int4: points lost | Changed | File (kB): float32, int8, int4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tutorial (`08-smaller-models.mjs`) | 10 | 92.06% | 0.00 | 0.0% | −0.39 (−0.59 to −0.20) | 1.5% | 90, 30, 20 |
| `mnist` | 5 | 97.35% | 0.01 (−0.01 to 0.03) | 0.04% | 0.18 (0.13 to 0.23) | 0.8% | 411, 108, 57 |
| `mnist-cnn` | 3 | 98.84% | 0.01 (0.00 to 0.02) | 0.03% | 0.07 (−0.03 to 0.17) | 0.4% | 889, 232, 122 |
| `cifar10-cnn` | 10 | 72.16% | 0.17 (0.09 to 0.29) | 1.0% | 9.28 (8.41 to 10.14) | 24.2% | 500, 137, 76 |

The mean of the three seeds, and in brackets the least and the most. The mean loss on the test samples moves the same way: on `cifar10-cnn` from 0.841 to 0.843 in int8 and to 1.184 in int4.

Where `cifar10-cnn`'s int4 cost comes from, on the model of seed 0 (73.21%): a probe rounded some kernels and kept the others in float32, setting the model's weights through its internals as `suggest()` does. Its rounding is the export's: with every kernel in int8 or int4, it gives the export's results exactly. "Clipped" scales are, per channel, the one of least squared error among the largest magnitude × r / 7 for r from 0.30 to 1.00, the values beyond it saturating: a better scale, chosen without training.

| Kernels in int4 | Accuracy | Changed |
| --- | ---: | ---: |
| every kernel, as the export | 63.92% | 2,542 |
| only `conv2d_1` ([3, 3, 3, 32]: 27 values a channel) | 70.63% | 1,348 |
| only `conv2d_2` ([3, 3, 32, 64]) | 71.83% | 833 |
| only `conv2d_3` ([3, 3, 64, 64]) | 72.63% | 489 |
| only `dense_1` ([1024, 64]) | 72.95% | 495 |
| only `dense_2` ([64, 10], the scores) | 71.42% | 1,135 |
| every kernel but `conv2d_1`, which is int8 | 68.77% | 1,764 |
| every kernel, clipped scales | 66.45% | 2,157 |
| every kernel but `conv2d_1` (int8), clipped scales | 72.13% | 892 |

What it shows:

- **int8 costs nothing measurable** on the MNIST models, and 0.1 to 0.3 points on `cifar10-cnn`. These models give no reason to train through int8; the case for this plan is int4. int8 stays in plans for weights that int4 would cost too much.
- **int4 is cheap on the MNIST models** (0.2 points or less; the tutorial's even gains, by chance, on 512 samples) **and costly on `cifar10-cnn`**: 9 points, a quarter of the test images change class.
- **No single weight is to blame.** Alone, each costs 0.3 to 2.6 points: the first convolution most (15 levels for each 3 × 3 × 3 filter), the scores' layer next. Together their costs compound to 9.3, more than their sum (6.6).
- **Two remedies without training recover most of it**: the first convolution in int8 (864 values: under 1% of the bytes) and clipped scales. Together they give 72.13%, 1.1 points under float32. So step 5 compares training through the rounding with this too, at the same bytes, not only with the export's int4: training is worth it where it beats a mixed int8 and int4 plan with clipped scales. This bears on decision 1 and open question 1.

## Trained through the rounding (step 5)

`tests/bench/inference/quantized.mjs --finetune 2` takes each trained model of step 1 (the same seeds give the same models: their accuracies repeat step 1's to the digit), applies a plan to it with a new Adam at a tenth of the training's learning rate, fine-tunes it for 2 epochs on its training set, and measures its file, saved and loaded. Four plans: every kernel in int8; every kernel in int4; "mixed", the first kernel in int8 and the others in int4, which step 1 found best without training; and none, `float32`, the control. The control is needed because two more epochs help these models anyway: `cifar10-cnn` gains 2.6 points in float32 alone, so against the trained model int4 would seem to gain 1.5 points. Before fine-tuning, the int8 and int4 plans give exactly the exports' accuracies. On the CPU (`"wasm"`, 16 threads, WSL), at commit `1008e23`:

```sh
node tests/bench/inference/quantized.mjs --seeds 3 --threads 16 --finetune 2 --json tests/bench/baselines/2026-12-06-wsl-quantized-finetuned.json
```

| Model | Trained | Fine-tuned in float32 (the control) | int8: points under the control | int4: points under the control | Mixed: points under the control | Time of an epoch: float32, int8, int4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tutorial | 92.06% | 92.77% | 0.00 | 0.59 (0.39 to 0.98) | 0.13 (−0.20 to 0.59) | under 0.1 s |
| `mnist` | 97.35% | 97.51% | −0.01 (−0.02 to 0.00) | 0.03 (0.00 to 0.06) | 0.00 (−0.06 to 0.07) | 3.1, 3.7, 4.9 s |
| `mnist-cnn` | 98.84% | 99.11% | 0.01 (−0.01 to 0.03) | 0.01 (−0.01 to 0.05) | 0.03 (−0.03 to 0.06) | 19.3, 20.7, 23.4 s |
| `cifar10-cnn` | 72.16% | 74.76% | 0.06 (0.03 to 0.10) | 1.09 (1.04 to 1.12) | 0.65 (0.30 to 1.16) | 33.3, 34.0, 35.0 s |

The mean of the three seeds, and in brackets the least and the most. The tutorial's 512 samples make a sample 0.2 points: its int4 is two or three samples under the control. Its files fine-tuned: 21.8 kB in int4, against the export's 19.6.

What it shows:

- **Training through the rounding recovers int4.** On `cifar10-cnn`, int4 went from 62.88% as exported (9.28 points under the trained model) to 73.67% after two epochs, 1.09 points under the control. The mixed plan ends 0.65 under the control at the same bytes (80.6 kB against 80.1). On seed 0, int4 fine-tuned gives 73.94% and mixed 73.90%, against 72.13% for the best plan without training (mixed, with clipped scales). Training is worth it, so decision 1 stands: scales from the largest magnitude, not learned.
- **int8 matches the control** within 0.1 point on every model, and int4 within 0.06 on the MNIST models.
- **The learning rate matters.** On `cifar10-cnn` seed 0, fine-tuning at the training's own rate (0.001, `--rate 1`) gave 73.11% in int8, 70.70% in int4 and 72.42% mixed; at a tenth (0.0001), 74.96%, 73.94% and 73.90%. A tenth is the default of `--rate` and the tutorial's advice.
- **The cost of a step** is the rounding of each planned weight (a reduction and a few element-wise passes): 2% an epoch in int8 and 5% in int4 on `cifar10-cnn`, 7% and 21% on `mnist-cnn`, 19% and 58% on `mnist`, whose Dense weights are large next to the work done with them. Inference from a file pays none of it: the file holds codes and scales.
- **A fine-tuned model's file is larger than the export's** by its graph's pass that reads the masters (`evaluate()` with `{ "weights": "master" }`): 4.3 kB on `cifar10-cnn` (80.1 against 75.8 kB in int4), 2.2 kB on the tutorial's. Weights are what grows with a model; leaving that pass out of a model file is a possible follow-up.

The tutorial, `examples/getting-started/09-integer-weights.mjs` (a classifier of 64 features in units of 1/16 to 8, a Dense layer of 128 units): trained 82.2%; exported in int8 82.4% and in int4 80.1%; with int4 kernels fine-tuned for 3 epochs at a tenth of the learning rate, 81.8%. `suggest()` with `maxMetricDrop: 0.01` puts the hidden kernel in int4 and the scores' in int8, 38,440 bytes of weights to 6,480. The fine-tuned model's file takes 27,234 bytes (52,397 in float32), and loaded predicts the same scores, bit for bit.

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

A variable whose `dtype` is a signed integer and whose `masterDType` is a float is a *scaled weight*: kept and trained in the float, used and saved as codes with a scale per channel of its last axis. This is the master-weights rule as it stands, with one new case: a narrow float's read is followed by a `cast`, a scaled weight's by a `fakeQuantize`.

- **Reads.** The builder's `ops.read()` emits `fakeQuantize` instead of `cast` for a scaled weight, so a custom layer or graph gets one as it gets the cast of a narrow float; with `graph.masterReads`, it reads the master as it is.
- **Saving** (`savedModel()` in `src/model/save.js`). A model file holds the weight as codes, `<name>/codes`, and a scale, `<name>/scale`, made from the master with `quantizeValues` (the scale in the master's dtype). Each `read` and `fakeQuantize` of it in the saved graph becomes reads of the two and a `dequantize`, as `quantizeGraph()` does today. A loaded file is therefore the same model as a quantized export, and it predicts what the trained model predicted, bit for bit on a CPU. A checkpoint (`{ "optimizer": true }`) keeps the graph as it is, with the master, so training resumes exactly.
- **Graph format 5.** Until now, the `Variable` constructor refused an integer variable with a float master ("master weights are for floats"), so no saved graph holds one. Now it is a scaled weight, a new kind of data that an older version would refuse with a less clear message: raise `GRAPH_FORMAT`, as format 4 did for multiples of the batch dimension, and keep reading formats 3 and 4, which mean what they did.
- **Code that reads a variable's dtype** learns the rule:
    - `tensorsOf()` counts a trained variable with a float master as a weight, so `planOf()` shows "int8" (in step 3, with the plans that take it: before, `apply(model, planOf(model))` would refuse "int8").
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

1. **Measure first** (done, 2026-12-06: [the results](#what-int8-and-int4-cost-now-step-1), and `tests/bench/inference/quantized.mjs`, which step 5 runs again). On the tutorial classifier of `examples/getting-started/08-smaller-models.mjs` and the `mnist`, `mnist-cnn` and `cifar10-cnn` benchmark models, record the accuracy of the trained model, and of its export with `quantize: "int8"` and `"int4"` after training. The numbers go into this plan, as the baseline that step 5 measures against. If int8 costs nothing measurable, say so: then the case for this plan is int4.
2. **The op and scaled weights** (done, 2026-12-06): `fakeQuantize` with its tests; scaled weights in the builder, the variable stores, saving and loading, checkpoints, and graph format 5; `quantizableWeights()`; and `applyPlan()`'s rounding of an int8 or int4 weight with `fakeQuantize` (`edit.js`, `masterFor()`), which no public plan reaches yet, so that the tests make scaled weights as plans will.
    - Tests: a graph with a scaled weight trains (its master moves, through the straight-through gradient), saves and loads, and the loaded file predicts what the trained model predicted, bit for bit on `"js"` and `"wasm"`.
    - A checkpoint resumes exactly; a file of graph format 4 still loads; a GPU case trains within tolerance.
    - As built: `tests/scaled-weights.test.js` (training, the model file, the checkpoint, `export({ quantize })` of such a model, an assigned scaled weight, and the compiled step against the interpreter), cases in `graph.test.js`, `kernels.test.js`, `autodiff.test.js`, `model-file.test.js` (formats 3 and 4) and `pytorch.test.js`, and a WebGPU case in `tests/webgpu-cases/training.js`. In a checkpoint a scaled weight has no "weight" entry, only its master (codes without their scale would mean nothing); loading asks for the master instead, and `loadWeights()` takes it.
3. **Plans** (done, 2026-12-06): `plan.js` accepts `"int8"` and `"int4"` for weights of two dimensions or more, `tensorsOf()` counts scaled weights, and `edit.js` (which rounds them since step 2) applies them; the declarations change (`src/types/precision.d.ts`: `Plan`, `apply`).
    - Tests: an applied plan gives the results of the same model with its weights rounded by hand (a custom layer that calls `dequantize(quantize(...))`), bit for bit, in evaluation, prediction and training.
    - Its export loads and predicts the same; the PyTorch export matches `predict()`; biases, activations and vectors are refused with the names that fit; a GPU case.
    - As built: `tests/precision.test.js` rounds by hand with an op of its own (`ops.define`: `dequantize(quantize(...))` with the scale of each column, the gradient straight through), and also saves and loads an applied model, resumes it from a checkpoint, and moves its weights by later plans (to int4, back to float32); the PyTorch test and the GPU case of step 2 now make their models with `gw.precision.apply()`. `suggest()` on a model with a scaled weight leaves it as it is until step 4, and counts its codes without their scales.
4. **Suggesting** (done, 2026-12-06) with `"int8"` and `"int4"`: `candidates.js` (the bytes, with the scales) and the rounding of the copy's weights. Tests: every cost reported equals the applied plan's measurement, bit for bit, and a weight with one large value per channel stays int8 where int4 would cost too much.
    - As built: the copy's weight is set to `scaledValues()` (`src/model/quantize.js`: `quantizeValues()`, then each code times its scale in the weight's dtype). That is the applied plan's value only where the weight is float32 or float64 without a master, the dtype `fakeQuantize` calculates in: a float16 weight kept in a float32 master would be cast to float16 after the copy's read, where the applied plan reads the float32 values. So only such weights try int8 and int4, and a scaled weight tries nothing. `suggest()` takes `"int8"` and `"int4"` in `dtypes` (not by default); `weightBytes()` counts a scale per channel in the master's dtype, which a model file holds (`tests/precision-suggest.test.js` checks the file). With one weight of 8 per channel among weights of 0.3 to 0.6, int4 costs 0.51 in loss and int8 0.001; without it, int4 costs 0.004.
5. **Measure, teach, and document** (done, 2026-12-06: [the results](#trained-through-the-rounding-step-5)).
    - Fine-tune the models of step 1 with int8 and int4 plans, and record the accuracy against step 1's, and on `cifar10-cnn` against the mixed plan with clipped scales of step 1 (72.13% on seed 0).
    - Write a tutorial: a section in `08-smaller-models.mjs`, or `09-integer-weights.mjs` if that grows too long.
    - Update the README, the core plan (the status line of "Scaled quantization"), the precision plan's open question 1 (pointing here), `docs/architecture/model.md` and `api.md`, the website's documentation (`docs/website/pages/docs/saving.html`, "Narrower weights"), and `examples/README.md`; then move this plan to `done/`.
    - As built: `quantized.mjs --finetune` (with `--rate`, and the float32 control, which the first runs lacked); `examples/getting-started/09-integer-weights.mjs`, run by CI; the README's "Smaller models", the website's "Saving" page, the core plan and the precision plan; the baseline `tests/bench/baselines/2026-12-06-wsl-quantized-finetuned.json`.

## Testing

On `"js"` and `"wasm"`, results are compared bit for bit: with models whose weights a custom layer rounds by hand, with the interpreter, and between a trained model and its loaded file. On a GPU, they are compared within the tolerances the GPU tests use, since a code next to a halfway point may differ by one. Everything also runs in `npm run test:wasm`, and the GPU cases run in Node where there is an adapter and in Chromium on SwiftShader.

## Risks

- **One large value per channel** makes its scale coarse for all the others in that channel, int4 most of all. Learned or clipped scales are the usual remedy (open question 1); after training, clipped scales won back 2.5 of `cifar10-cnn`'s 9.3 points (step 1). Training through the rounding did without them: `cifar10-cnn`'s int4 ends 1.1 points under its float32 control (step 5).
- **Oscillation.** Late in training, a master near a halfway point can flip between two codes from step to step, as QAT papers report. A smaller learning rate for fine-tuning is the usual advice, which the tutorial gives: at the training's own rate, `cifar10-cnn`'s int4 reached 70.70%, at a tenth 73.94% (step 5).
- **Cost of a training step:** a reduction and a few element-wise passes per planned weight, and the masters kept beside the rounded values. Step 5 measured 2% to 5% an epoch on `cifar10-cnn`, and up to 58% on `mnist`, whose Dense weights are large next to the work done with them.
- **Two forms of a model.** A checkpoint holds masters and `fakeQuantize`; a model file holds codes and `dequantize`. The tests compare both with the trained model, so they cannot drift apart.

## Decisions

Confirmed (2026-12-06):

1. **Weights only**, int8 and int4, symmetric, with one scale per channel of the last axis taken from the largest magnitude at every step, as `export({ quantize })` takes it, not learned.
2. **Through precision plans** (`plan.weights[name] = "int8"`), with no new namespace or option.
3. **A scaled weight is a variable** with an integer dtype and a float master (graph format 5), not a pattern in the graph.
4. **The gradient passes straight through**, without clipping; with these scales, clipping would change nothing.
5. **The promise:** on a CPU, the fine-tuned model, its file, and a quantized export of the same masters predict the same values, bit for bit.

## Open questions

1. **Learned or clipped scales** for int4: a step size trained with the weights (LSQ), or a scale below the largest magnitude chosen from the values. Either breaks the identity with `quantizeValues`, so the file would store the scale the model trained with. Clipped scales would also help `export({ quantize })` itself, with no training and no change to loading (a file holds any scale): 63.92% to 66.45% on `cifar10-cnn` (step 1). After training through the rounding, they could still win back some of the 1.1 points that `cifar10-cnn`'s int4 keeps under its control (step 5).
2. **Integer activations and integer kernels** (speed, not size): `quantizedMatmul` with activations quantized, through a rewrite rule, and kernels that calculate in integers (WGSL's `dot4I8Packed`, the dot products of WebAssembly's relaxed SIMD). A plan of its own. Taken up by [8-bit products](../2026-12-17-int8-products.md) (2026-12-17), for the desktop GPUs' matrix units first.
3. **Layers with int8 weights from the start** (a `dtype` option of `Dense` and `Conv2D`): with the read rule above, `Layer.addVariable` giving such a variable a float32 master is most of it.
4. **Embedding tables**: a scale per row (per token) instead of per channel of the last axis, which a quantized export uses for every weight today.
5. **Other widths and per-block scales**: int2 and int3, and int4 with a scale per block of 32 values, as GGUF's 4-bit formats use (MXFP4 does the same for 4-bit floats).
6. **The master pass in model files**: a model with scaled weights saves the pass that reads the masters (`evaluate()` with `{ "weights": "master" }`) in its model file too, where only a checkpoint has the masters: 4.3 kB of graph on `cifar10-cnn` (step 5).
