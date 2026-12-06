# Plan: Precision optimization

**Status:** milestone 9 of [2026-11-27-core-architecture.md](../2026-11-27-core-architecture.md#milestones), which leaves its design to this plan. All 3 steps are implemented (2026-12-01): plans and applying them, suggesting plans for smaller files, and a tutorial. Its open questions are later work: scaled integers, speed, scales for floats, and memory.
**Date:** 2026-12-01

## Goal

Make a trained model smaller while keeping it accurate, by giving its weights and its layers' outputs narrower float dtypes, chosen from measurements rather than by hand:

```js
const suggestion = await gw.precision.suggest(model, {
    "data": validation,                       // a Dataset: what accuracy is measured on
    "goal": { "maxMetricDrop": 0.005 }        // accuracy may fall by at most half a point
});
console.log(suggestion.planned.fileBytes, "bytes of weights instead of", suggestion.baseline.fileBytes);

// The plan is plain data: inspect it, edit it, apply it.
suggestion.plan.weights["dense/kernel"] = "float16";
const small = await gw.precision.apply(model, suggestion.plan);
await small.fit(train, { "epochs": 1 });      // fine-tuning with the narrow dtypes in place
await small.export(write);                    // the narrow weights are what the file holds
```

## What it builds on

All of it exists (milestones 1 to 5):

- **Dtypes of any width** (`src/core/dtype/`): float16 (native in `Float16Array`), bfloat16, `fp8_e4m3`, `fp8_e5m2`, `fp4_e2m1` and any `float…_e…m…`, each with exact rounding on every backend.
- **A dtype on every value**, promoted by the ops' rules: an op whose float inputs are all narrow gives a narrow result, rounded once where its kernel stores it; one input of float32 makes it float32. Kernels read each operand from its own array and calculate in the result's dtype, so a product of a float16 input and float32 weights reads the 16-bit values as they are.
- **`cast`**, whose gradient passes straight through (the straight-through estimator), so training through rounding works as it is.
- **Master weights**: a trained variable narrower than float32 is kept and trained in float32 and rounded where a layer reads it (`read` then `cast`); checkpoints save the masters; `evaluate()` and `predict()` with `{ weights: "master" }` use them unrounded.
- **Editing a saved graph** (`src/model/quantize.js` does it for `export({ quantize })`) and **rebuilding a model from it** (`rebuildModel()`, as `load()` does), so applying a plan needs no layer objects and works on loaded models too.
- **Kernel dtype entries** (`{ storage, compute, accumulate }` in `src/backend/kernels.js`) and the diagnostics built on them (`dtype-widened`: "fp8_e4m3 is calculated in float32 here"), which say where a narrow dtype is not calculated natively.

## Scope

Decided with the user on 2026-12-01:

- **Floats first.** A plan gives weights and layer outputs narrow *float* dtypes, which a `cast` rounds with no scale to choose. Scaled integers (int8, int4 with a scale per channel, simulated in training by a fake-quantize op) are a later step.
- **A new model.** `gw.precision.apply(model, plan)` resolves to a new model; the original stays as it is, for comparison. Fine-tuning is `fit()` on the new model, so `apply` needs no fine-tuning option. (This replaces `model.applyPrecision(plan, { finetune })` of the core plan's sketch.)
- **Size and accuracy.** `suggest()` meets an accuracy goal with the fewest bytes. No kernel calculates natively in a narrow dtype yet (WebGPU stores float16 in 16 bits but calculates in float32), so a plan saves size, not time. The suggestion reports, from the kernel registry, where a dtype is calculated in a wider one, so that kernels that calculate natively later count without changing this design. Native float16 arithmetic stays with the WebGPU work of milestone 3. (Memory turned out not to be saved either, for now: see [Measuring](#measuring).)

## Design

### Plans

A plan is plain JSON-able data: a dtype for weights, by variable name, and for layer outputs, by layer name. What it does not name keeps its dtype.

```js
{
    "weights": { "dense/kernel": "fp8_e4m3", "dense/bias": "float16" },
    "activations": { "dense": "bfloat16" }
}
```

- **Weights** are the trained float variables of the model (what `fit()` updates), not its other state: a BatchNormalization layer's averages, the metrics' accumulators and the optimizer's state keep theirs.
- **Activations** are a layer's outputs: the float values its ops make that other layers, losses or the model's outputs use. A layer that makes no value of its own (Dropout outside training returns its input) has none there. The plan names the layer, and every float output of it gets the dtype.
- **Dtypes** are float dtypes, by name or `gw.dtypes.Float` object; a wider one than now is allowed too (float64 for a weight).
- `gw.precision.planOf(model)` gives the plan a model has now: every weight and every layer with outputs, with their dtypes. It is where the names come from, and a starting point to edit.

### Applying a plan

`apply(model, plan, { resources?, compile?, optimizer? })` makes the model's saved form, edits it (`src/precision/edit.js`), and builds a model from it as `load()` does, on the model's own resources and compile options unless given others.

**A plan rounds values; it never changes how an op calculates.** The layers chose their dtypes when they were built (a BatchNormalization layer given a narrow input casts it to float32 first; one built for float32 has no such cast), and a loaded model has no layer objects to ask again. So every op of the applied model gives the dtype it gave: an input of a new dtype is passed as it is where the op gives the same dtype with it (it reads the narrow values directly, and they take less memory where the device stores them narrow), and cast back to the dtype it had, after the rounding, where the op would give another dtype or does not take it (`normalize` takes one dtype for all). The applied model's results are therefore those of the model with the planned values rounded ("fake quantization"), bit for bit on a CPU, which is what the tests compare against. That a narrow dtype is also *calculated* in, where a kernel calculates natively in it, is for a later step (open question 2). In the saved graph:

1. **Weights.** A weight whose dtype changes gets the new dtype; its master stays what it was (float32 for a float32 weight, which now gets one), or becomes float64 for a packed float that float32 cannot hold, as `Layer.addVariable` decides. Each `read` of it in the training and inference passes is followed by a `cast` to the new dtype (the cast that is there already is changed). The new model starts from the original's values: its masters, unrounded.
2. **The master pass.** A model whose weights first get masters from the plan has none yet: it is made as a copy of the inference pass whose reads of the planned weights are not cast, as the build makes it with `graph.masterReads`. `evaluate()` and `predict()` with `{ weights: "master" }` then show what the narrow weights cost.
3. **Activations.** Each float value of a planned layer that a node of another scope uses, or that is a model output, gets a `cast` in the layer's scope, in every pass, and those uses read the cast.
4. **Every node** is added again to a new graph, so that its rules see the new dtypes, and keeps its dtype as above.
5. The model's description (outputs, losses, metric updates and results) follows the nodes that moved.

The new model is an ordinary model: `fit()` trains its masters through the casts (quantization-aware training, with the straight-through estimator), `export()` saves the narrow weights (and with `optimizer: true` the masters), `load()` needs nothing new, and `diagnostics()` says where the narrow dtypes are calculated in a wider one. A fresh optimizer of the original's settings trains it; one that cannot be saved (a class of one's own, a learning rate given as a function) must be passed as `optimizer`, as for `load()`. PyTorch export takes float16, bfloat16 and the two fp8 formats, and refuses the others with the layer named, as it does now.

### Measuring

`suggest()` measures a model with `evaluate()` on the given data: its loss (the sum of its losses, weighted as in training) and its metrics. The goal says what may change, in absolute numbers:

- `maxLossRise`: the loss may rise by at most this much;
- `maxMetricDrop` (a metric where higher is better: accuracy, PSNR) or `maxMetricRise` (lower is better: mean absolute error), of `metric` (an index into the model's metrics, default 0);
- `maxBytes`: the weights may take at most this many bytes in a file.

At most one of the first three, and at least one key. With an accuracy key, `suggest()` finds the smallest plan that keeps to it, stopping early once `maxBytes` (if given) is reached; with `maxBytes` alone, the most accurate plan of at most that size.

**Size is the weights' bytes in a file**, at their dtypes' bits (fp8 1 byte, fp4 half a byte). `suggest()` narrows weights only. The suggestion also reports, for the model and the planned one, the peak memory that the prediction step plans for one batch of the data on the resource (`memoryBytes`, from the step's memory plan, compiled and not run; null on another instance's resource). It grows with a plan: narrowed weights keep their masters, and every step rounds them anew.

**Why not memory as well** (decided on 2026-12-01, after measuring; the first version of this plan had `minimize: "memory"`): a plan rounds a layer's output with a cast after the op that makes it. Where that op is element-wise, the cast is fused into its kernel and the narrow value is the only one stored; but most layers end in an op that is not (a Dense layer's `dense`, which the rewrite rules make of its product, bias and activation; `normalize`), so the cast is a kernel of its own, and both copies live at once. Measured on a network of three Dense layers of 128 units (batch 64, the CPU): the prediction step plans for 66 KB; with the outputs of any one or two of the layers in float16, 82 KB; with all three, 50 KB. Where the op that uses the output cannot read it narrow (`normalize`), the plan gets it back in float32 too. A peak is where the values that live together weigh most, so it does not add up per tensor, and a greedy search cannot find such all-or-nothing combinations. Layer outputs save memory once kernels write narrow results themselves (open question 4); until then a plan of one's own may still narrow them, for their rounding.

### Searching

Building and compiling a model for every candidate plan would cost seconds each (more on a GPU, which compiles shaders). Instead, `suggest()` builds one copy of the model on the resource, and measures a plan by setting the copy's weights to their values rounded to the plan's dtypes (cast to the dtype, then back to what each is kept in) before evaluating it: no compiling, one evaluation per plan, and only the weights that change are set (a GPU uploads them). This is exact: a plan never changes how an op calculates, so the applied model's ops calculate from the rounded values, as the copy's do; and a weight's values rounded to a dtype that its own holds exactly are values of its own dtype, so a weight that has a master and is cast after its reads gets them unchanged. The host rounds as a cast does on every backend. On a CPU, every cost the suggestion reports is the applied model's, bit for bit, which a test checks. (The first version of this step used a *probe*, a graph in which each weight's reads became a choice among its roundings, switched by bool variables; it was exact too, but rounded every weight several ways in every batch: 11 s for the 62 evaluations of the network above on the CPU, against 0.8 s now.)

1. **Baseline:** the copy as it is; each weight's largest magnitude comes from its values, for the report: a value beyond a format's largest one saturates (`fp8_e4m3` holds up to 448, `fp4_e2m1` up to 6), and one below its smallest becomes 0.
2. **Sensitivity:** each weight alone in each candidate dtype, from the heaviest to the lightest, stopping after a group of dtypes of one weight that all cost more than the goal allows (a lighter one would cost more still). At most weights × dtypes evaluations.
3. **Greedy narrowing:** from the model as it is, repeatedly take the step (one weight to its next lighter dtype that fits the goal alone) that saves the most bytes per unit of cost alone, and evaluate the plan with it; keep it if the plan still meets the goal, otherwise leave that weight where it is. Stop when no step is left (or `maxBytes` is reached). At most one evaluation per step.
4. **Check:** apply the plan, as `apply()` does, and evaluate that model, for the report and its diagnostics; on a GPU, where it may differ from the copy by rounding, take back the last steps, one at a time, while it misses the goal.

Candidate dtypes are `dtypes` (default `float16`, `bfloat16`, `fp8_e4m3`, `fp8_e5m2`; `fp4_e2m1` and `float…_e…m…` formats when asked), each weight taking those that its dtype holds exactly and that take fewer bits. The analysis runs on one resource, `resource` (default the model's first).

The suggestion is `{ plan, goalMet, baseline, planned, tensors, evaluations, diagnostics }`: the plan; whether it meets the goal; the measures of the original and of the applied model (`{ loss, metrics, fileBytes, memoryBytes }`); per weight its name, shape, dtype before and planned, bytes before and planned, largest magnitude, and its cost alone in each dtype measured; the number of evaluations; and the applied model's diagnostics on the resource (where a dtype is calculated in a wider one, which variables have masters). The data should not be the training data: a plan fitted to the data it is measured on promises more than it keeps.

### Declarations

A new namespace, `src/types/precision.d.ts`, exported as `gw.precision`: `Plan`, `planOf(model)`, `apply(model, plan, options?)`, `Goal`, `SuggestOptions`, `Measure`, `TensorReport`, `Suggestion`, `suggest(model, options)`. The model's internals are reached through a symbol of `src/model/model.js` (as `READY` is), and every call goes through the model's call queue, so it waits for a running `fit()` and fails on a disposed model.

## Steps

1. **Plans and applying them** (done, 2026-12-01): `planOf`, `apply` (`src/precision/`: `tensors.js` finds the weights and layer outputs in the saved form, `plan.js` checks plans, `edit.js` edits the graph, `index.js` reads the model's values through its call queue, `Model[INTERNALS]`, and builds the new model as `load()` does), the declarations of the whole namespace (`src/types/precision.d.ts`), and `tests/precision.test.js`: a plan applied gives the results of the model with the same values rounded by hand (custom layers that cast to the dtype and back), bit for bit on `"js"` and `"wasm"`, in evaluation, prediction and training; the master pass equals the model with only the layer outputs rounded; normalization parameters and a model's outputs can be narrowed; an empty plan changes nothing; an applied model saves its narrow weights in their bits, loads, and resumes from a checkpoint exactly; weights that are narrow already go narrower, or back to their masters; several resources; plans, options and models that do not fit are refused, with the names that fit. `tests/pytorch.test.js` runs an applied model in PyTorch. Tried on a GPU: the applied model's loss within 1e-9 of the CPU's, in evaluation and fine-tuning.
2. **Suggesting** (done, 2026-12-01): `src/precision/`: `goal.js` (the options and the goal, and its cost), `candidates.js` (the weights and their bytes), `search.js` (sensitivity and the greedy search, apart from what it measures), `suggest.js` (the copy with rounded weights, the check and the report); `model.js` gained `predictionPeak()`, the memory a prediction step plans, compiled and not run; a Dataset says its batch size to the library (`BATCH_SIZE`). Tests (`tests/precision-suggest.test.js`): every cost reported equals the applied plan's measurement, bit for bit, and the model does not change; weights of 800 and 1/800 stay in float16 because `fp8_e4m3` saturates the one and loses the other; each kind of goal (a metric's rise, bytes alone, bytes with accuracy, a goal that cannot be met); the report's memory equals the prediction step's planned peak; options that do not fit. Tried on a GPU: the same plan as on the CPU, the losses within 1e-8. On the network of three Dense layers of 128 units, with fp4 allowed and the mean absolute error allowed to rise by 0.001: the weights from 142 KB to 35 KB, with the error lower than before.
3. **A tutorial and the documents** (done, 2026-12-01): `examples/getting-started/08-smaller-models.mjs`, which CI runs: a classifier of 128-unit Dense layers is trained, `suggest()` keeps its accuracy within a point (fp4 for the biases, fp8 for the kernels, since fp4 alone costs a kernel 1.6 to 13 points), the plan is edited and applied, the smaller model is fine-tuned, and its file (38 KB instead of 97 KB; its weights 21 KB instead of 85 KB) loads and predicts as it does. README, AGENTS.md and the core plan say what is implemented; this plan moved to `done/`.

## Testing

On `"js"` and `"wasm"`, applied models are compared bit for bit with models built by hand; on a GPU, within the tolerances the GPU tests use. `suggest()` is tested on small models whose sensitivities are known by construction (values beyond a format's range, a layer whose output is tiny next to its input), so that the plan it finds is predictable. Every test runs in `npm run test:wasm` too, and the GPU cases where there is a GPU.

## Risks

- **Cost of measuring.** Weights × dtypes evaluations over the data, and one per step of the search. Setting rounded weights avoids compiling, and stopping at the first group of dtypes over the goal cuts the rest; the data's size is the user's lever, and the suggestion counts its evaluations.
- **Greedy is not optimal.** Steps are taken one at a time by their cost alone, and costs do not add up exactly. The check on the applied model keeps the promise of the goal; a better search (several steps at a time, or a cost from gradients) can come later without changing the API.
- **Overfitting to the data**, see above.

## Decisions

- 2026-12-01 (with the user): floats first, scaled integers later; `apply` returns a new model, and fine-tuning is `fit()`; the goal is size and accuracy, with speed counted once kernels calculate natively in narrow dtypes.
- 2026-12-01: a plan names weights by variable and activations by layer, and leaves out what it does not change; layer outputs are the float values a layer's scope makes that other scopes use; the original's masters are the new model's starting values; one model that measures every candidate plan instead of a model compiled per plan (a probe graph at first, see step 2); goals in absolute numbers, with the direction in the key's name (`maxMetricDrop`, `maxMetricRise`), since a loaded model's metrics are names without classes.
- 2026-12-01 (step 2): `suggest()` minimizes the weights' bytes in a file only, and reports the prediction step's planned memory; layer outputs are not suggested (see [Measuring](#measuring)). It measures a plan by setting a copy's weights to their rounded values, not with a probe graph.
- 2026-12-01 (step 1): a plan rounds values and never changes how an op calculates (see [Applying a plan](#applying-a-plan)). The first version let the ops after a narrowed value promote, which made a BatchNormalization layer built for float32 take its statistics in float16, or refuse the dtypes outright (`normalize`); and it made the probe approximate.

## Open questions

1. **Scaled integers:** int8 and int4 weights with a scale per channel, trained through a fake-quantize op (its gradient straight through); scales chosen from the measured ranges. Done (2026-12-06): see [the integer-weights plan](../2026-12-06-integer-weights.md).
2. **Speed in the cost:** once a backend calculates natively in a narrow dtype (WebGPU in float16), a plan could also say what layers calculate in (`compute: { <layer>: "float16" }`), and `suggest()` could minimize time, from kernel costs or measured steps.
3. **Per-tensor scales for floats** (fp8 with a scale, as FP8 training recipes use), which would let `fp8_e4m3` hold values beyond 448.
4. **Memory:** layer outputs save memory once kernels write their results in a narrow dtype themselves (an epilogue that rounds as it stores, as `dense` adds its bias), so that no float32 copy is made first; then `suggest()` could minimize the planned peak, with a search that is not greedy per tensor (the peak does not add up). Narrowed weights would save memory on a device if a model for inference only kept no masters.
