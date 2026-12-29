# Plan: The work on weights kept between runs

**Status:** done (2026-12-29): every step, [what was measured](#what-was-measured-step-5) below; the open questions stay the owner's. The owner chose this plan on 2026-12-29, from open question 4 of [convolutions finished by the work after them](2026-12-29-convolutions-finished.md), and to carry it through. The [decisions](#decisions-proposed) are proposed, and stand until the owner changes them. A step's work on its weights alone runs once and is kept on its resource until a weight it reads is written (`compile.hoisting`, on by default), on every backend. In bfloat16, a prediction runs 38 to 200 fewer dispatches on `"vulkan"` and `"cuda"`, the zoo's predictions take up to 38% less time by the clock (the median 4.8%), and GPT-2 small writes a token in less time than in float32 on `"webgpu"`, `"vulkan"` and `"cuda"`, a third less than without the work kept. In float32 only the batch normalizations' square roots are kept, and MobileNet-V3-small's predictions take about 1% less. Training steps, which keep nothing, are unchanged.
**Date:** 2026-12-29
**Related:** [convolutions finished by the work after them](2026-12-29-convolutions-finished.md) (open question 4, and step 3's record, which counted the work); [the core plan](../2026-11-27-core-architecture.md) ("Compilation pipeline": constant folding).

## Goal

A step works out the values that come from its weights and constants alone at its first run, keeps them on its resource, and works them out again only after a weight they come from is written: by a training step, `setWeights`, `importWeights` or a file loaded. Examples are each batch normalization's `sqrt(variance + epsilon)` and each weight cast to bfloat16. So a prediction, an evaluation and a token of generation do none of that work while the weights stay as they are. A training step keeps the work on the weights it does not train: a frozen layer's, or the discriminator's in a generator's phase. This holds on every backend.

**Done when:**

- On every backend, a step's work on its weights alone runs once, and again only after a weight it reads is written. Results agree as they do now: bit for bit with the interpreter on the CPU, within float32's precision on a GPU. Tests cover each kind of write: a training step, `setWeights`, `importWeights`, a model loaded, an assignment in place, a phase that trains other weights, an evaluation's own accumulators, an optimizer's averages.
- GPT-2 small writes a token in bfloat16 in at most the time it takes in float32 on `"vulkan"` and `"cuda"`, where it now takes 1.3 to 2.2 times as long. `"webgpu"` holds bfloat16 in 32 bits (`backend/webgpu/dtypes.js`), so there the target is within 10% of float32.
- MobileNet-V3-small's and EfficientNet-B0's predictions run 31 to 157 fewer dispatches, and take less time by the clock, in float32 and in bfloat16. No training step takes longer.
- `gw.memory()` counts the memory of the kept values. A model's steps share them, a write to a weight they come from frees them, and a resource's memory limit can take them back. `compile.hoisting: false` turns all of this off.

## What was found (2026-12-29)

On the RTX 3090:

- **Generation.** GPT-2 small: the zoo's port (`tests/zoo/models/gpt2.js`) with random weights, a context of 256 and a prompt of 16 tokens, taking the best token each time. A token by the clock, the least of three runs of 48 tokens (a scratch script):

    | Backend | float32 | bfloat16 |
    |---|---|---|
    | `"webgpu"` | 4.16 ms | 6.34 ms |
    | `"vulkan"` | 4.71 ms | 6.28 ms |
    | `"cuda"` | 2.86 ms | 6.35 ms |

    A model in bfloat16 keeps each weight in float32 and reads it through a cast (`builder.read()` of `core/graph/builder.js`). So every token casts all 124 M weights again: it reads 496 MB and writes 248 MB, and its products then read the 248 MB of copies. A token in float32 reads the 496 MB once.
- **Predictions.** Step 3 of the plan before counted the generated units of a prediction whose inputs are weights alone. In float32, those are each batch normalization's `add, sqrt`: 31 of MobileNet-V3-small's 84 units and 48 of EfficientNet-B0's 145. Bfloat16 adds each weight's cast: 103 of 177 units (2.55 M values) and 157 of 273 (5.31 M values).
- **What the split keeps** (step 1). The split, applied to the zoo's networks as `"cuda"` compiles them, keeps the values below in a prediction. An evaluation keeps the same. A training step keeps nothing in any of them, since all their weights train.

    | Network | float32 | bfloat16 |
    |---|---|---|
    | ResNet-18 | 20 values (batch normalizations) | 82 values: 11.19 M, 21.3 MiB |
    | MobileNet-V3-small | 34 values | 176 values: 2.55 M, 4.9 MiB |
    | EfficientNet-B0 | 49 values | 262 values: 5.31 M, 10.2 MiB |
    | U-Net | 18 values | 82 values: 7.77 M, 14.8 MiB |
    | DeiT-tiny | none | 200 values: 5.72 M, 10.9 MiB |
    | ConvNeXt-tiny | none | 182 values: 28.59 M, 54.5 MiB |
    | DDPM | none | 328 values: 35.75 M, 68.2 MiB |
    | BERT-base | none | 201 values: 109.19 M, 208.3 MiB |
    | GPT-2 small | none | 196 values: 123.85 M, 236.2 MiB |
    | SmolLM-135M | none | 272 values: 134.52 M, 256.6 MiB |
    | The translator | none | 136 values: 11.70 M, 22.3 MiB |
    | The LSTM, GRU, TCN, GCN, GAT, MLP, two towers, DQN | 0 to 2 values | 4 to 28 values, 0.2 MiB at most |

    In float32 the values kept are each batch normalization's `sqrt(variance + epsilon)`, and an LSTM's two biases added. In bfloat16 they are also every weight's cast.
- **What exists.** Constant folding (`core/compiler/program/fold.js`) works out work on constants of up to 4,096 elements while the program is built. Nothing keeps work on variables, or on larger constants. PyTorch's autocast keeps the casts of weights only within one `with autocast()` block, and a prediction in the zoo's measurements opens one each time (`tests/bench/zoo/zoo_reference.py`). `torch.compile`'s freezing folds the weights as constants, for a model that no longer trains.

## What was measured (step 5)

On the RTX 3090, with `tests/bench/zoo/zoo-hoisting.mjs` (`--runs 3 --batches 5 --warm-up 2`): each network built twice on one resource, with `compile.hoisting` true and false, the two timed in turns in one process by the clock, the least of three runs each, each backend in a process of its own. A prediction warms up for 3 s first (`timing.mjs`). An evaluation and a training step (a `fit()` of five batches) warm up for 1 s of each side, and their samples are kept on the resource after their first pass (`cacheMemory`), so that they time the steps. The GPU drops to a lower clock (P3, 780 to 1,245 MHz) under work bound by the host, generation's on `"vulkan"` and `"cuda"` among it, so a table's times compare with each other, not with other plans'. A row that went against the others was timed again.

- **Generation.** GPT-2 small as [above](#what-was-found-2026-12-29), its three models timed in turns in one process (a scratch script; the least of five runs of 48 tokens):

    | Backend | float32 | bfloat16, kept | bfloat16, not kept |
    |---|---|---|---|
    | `"cuda"` | 4.53 ms | 4.11 ms | 6.18 ms |
    | `"vulkan"` | 4.52 ms | 4.42 ms | 6.40 ms |
    | `"webgpu"` | 3.90 ms | 3.80 ms | 6.25 ms |

    A token in bfloat16 takes less time than in float32 on the three backends, and a third less than without the work kept. In float32, GPT-2 keeps nothing.
- **The rule, corrected.** A prediction of MobileNet-V3-small in bfloat16 first kept 54 of the 103 units of its work on the weights alone: each batch normalization reads its weights rounded to bfloat16 and widened again to float32, and the split refused the widening, larger than its input. It now compares a value with the variables and constants it is worked out from ([which work is kept](#which-work-is-kept)), and keeps them. On `"cuda"`, a prediction of 128 images runs 142 dispatches against 245 without the work kept, 4.96 ms of the GPU's time against 5.81. In float32, it runs 82 against 113.
- **Dispatches** of a prediction, the same on `"vulkan"` and `"cuda"`, with the work kept against without:

    | Network | float32 | bfloat16 |
    |---|---|---|
    | MobileNet-V3-small | 82 against 113 | 142 against 245 |
    | EfficientNet-B0 | 134 against 182 | 220 against 377 |
    | ResNet-18 | 55 against 72 | 61 against 99 |
    | BERT-base | 118 against 118 | 145 against 345 |
    | GPT-2 small | 112 against 112 | 137 against 333 |

    MobileNet-V3-small and EfficientNet-B0 run 31 to 157 fewer, as the goal has it. BERT-base and GPT-2 small have no batch normalization, and keep nothing in float32.
- **Predictions in bfloat16**, a batch by the clock, with the work kept against without:

    | Network | Batch | `"cuda"` | `"vulkan"` | `"webgpu"` |
    |---|---|---|---|---|
    | ResNet-18 | 128 | 1.16 against 1.40 ms (−16.8%) | 1.22 against 1.43 ms (−14.9%) | 1.40 against 1.77 ms (−21.1%) |
    | MobileNet-V3-small | 128 | 4.20 against 4.38 ms (−4.0%) | 3.90 against 4.02 ms (−3.1%) | 7.84 against 8.41 ms (−6.8%) |
    | EfficientNet-B0 | 64 | 10.1 against 10.3 ms (−2.3%) | 9.30 against 9.45 ms (−1.6%) | 17.5 against 18.5 ms (−5.5%) |
    | BERT-base | 32 | 13.5 against 14.6 ms (−7.5%) | 14.2 against 15.1 ms (−5.8%) | 51.8 against 54.1 ms (−4.2%) |
    | ConvNeXt-tiny | 64 | 19.9 against 20.2 ms (−1.6%) | 20.2 against 20.5 ms (−1.4%) | 51.0 against 52.0 ms (−2.0%) |
    | DeiT-tiny | 128 | 11.3 against 11.4 ms (−1.5%) | 11.8 against 12.0 ms (−1.4%) | 51.0 against 52.1 ms (−2.1%) |
    | U-Net | 16 | 3.65 against 3.76 ms (−3.0%) | 3.57 against 3.68 ms (−2.8%) | 9.13 against 9.49 ms (−3.8%) |
    | DDPM | 64 | 26.2 against 26.8 ms (−2.2%) | 25.8 against 26.4 ms (−2.3%) | 64.6 against 66.7 ms (−3.2%) |
    | GPT-2 small | 8 | 12.9 against 13.6 ms (−5.3%) | 26.0 against 28.4 ms (−8.3%) | 37.2 against 39.5 ms (−6.0%) |
    | SmolLM-135M | 8 | 28.9 against 26.7 ms (+8.1%) | 40.9 against 41.8 ms (−2.1%) | 58.6 against 61.5 ms (−4.8%) |
    | The translator | 64 | 2.85 against 4.07 ms (−30.0%) | 2.78 against 4.45 ms (−37.6%) | 5.15 against 6.00 ms (−14.0%) |
    | LSTM | 32 | 0.347 against 0.350 ms (−1.1%) | 0.415 against 0.424 ms (−2.1%) | 0.319 against 0.390 ms (−18.1%) |
    | GRU | 32 | 0.310 against 0.334 ms (−7.3%) | 0.371 against 0.382 ms (−3.0%) | 0.258 against 0.321 ms (−19.7%) |
    | TCN | 32 | 0.272 against 0.335 ms (−18.9%) | 0.272 against 0.317 ms (−14.1%) | 0.449 against 0.611 ms (−26.5%) |
    | GCN | 1 | 0.358 against 0.374 ms (−4.4%) | 0.645 against 0.661 ms (−2.4%) | 0.568 against 0.569 ms (−0.2%) |
    | GAT | 1 | 0.623 against 0.628 ms (−0.7%) | 1.35 against 1.39 ms (−2.8%) | 1.18 against 1.21 ms (−2.5%) |
    | The MLP of tables | 256 | 0.173 against 0.210 ms (−17.5%) | 0.191 against 0.221 ms (−13.8%) | 0.364 against 0.476 ms (−23.6%) |
    | Two towers | 512 | 0.141 against 0.164 ms (−14.1%) | 0.163 against 0.185 ms (−11.8%) | 0.284 against 0.322 ms (−12.0%) |
    | DQN | 64 | 0.149 against 0.167 ms (−11.1%) | 0.191 against 0.198 ms (−3.2%) | 0.301 against 0.362 ms (−16.8%) |
    | The Q-network, one state | 1 | 0.073 against 0.089 ms (−18.1%) | 0.104 against 0.112 ms (−6.8%) | 0.259 against 0.321 ms (−19.4%) |

    All but one row take less time with the work kept: up to 38% less, the median 4.8%, the most where the weights' casts are a large share of a small prediction's work. The one, SmolLM-135M's on `"cuda"`, the last network of its run, took 17.6% less when timed again alone (23.3 against 28.3 ms, the least of five runs); in both runs the GPU spent most of its time in P3, between 825 and 1,245 MHz. An evaluation's batch, which also works out its loss and metrics, gains less: the median 2.8% less time, five rows of 60 at most 2.0% slower, and SmolLM-135M's on `"cuda"` 7.8% slower, as its prediction.
- **Predictions in float32** keep the batch normalizations' square roots alone, and an LSTM's two biases added. The median prediction takes 0.2% less time, the median evaluation 0.1% less. MobileNet-V3-small's predictions take 1.0 to 1.1% less on the three backends, EfficientNet-B0's 0.3 to 2.0% less, ResNet-18's 0.3% less on `"cuda"` and 6.0% less on `"webgpu"`. ResNet-18's on `"vulkan"` came out 10% slower; timed again with five runs, it was 0.4% slower, and its evaluation 2.2% faster. The rows of the networks that keep two values or none in float32 differ by up to 7% either way (the DQN's evaluation on `"cuda"` by 35%, at 2 ms): the clock's.
- **Training steps** keep nothing in these networks, since all their weights train (`plan().kept` is empty: BERT-base's in bfloat16 on `"cuda"` was checked), so they run the same program either way. Their rows differ all the same, most by up to 6% either way (the U-Net's float32 step on `"cuda"` by 16%, the two towers' bfloat16 step there by 11%), and those of the large networks in bfloat16 are mostly slower with the work kept on `"cuda"` and `"vulkan"`. The GPU's clock was still rising during their runs, and in the last of the three turns the side without the work kept comes second, at the higher clock. Timed again (a scratch script: five runs of ten batches in turns, after 2 s of each model), with the two models made in either order, BERT-base's first two fits of each model took 57 to 72 ms a batch, and the later ones 53.3 to 53.6 ms:

    | Network | Made first | Kept | Not kept |
    |---|---|---|---|
    | BERT-base, bfloat16 | kept | 53.37 ms | 53.36 ms |
    | | not kept | 53.33 ms | 53.32 ms |
    | EfficientNet-B0, float32 | kept | 64.55 ms | 64.40 ms |
    | | not kept | 64.42 ms | 64.67 ms |
    | MobileNet-V3-small, bfloat16 | kept | 23.80 ms | 23.98 ms |
    | | not kept | 24.12 ms | 23.92 ms |

    The two of a pair differ by 0.8% at most, and which is faster follows the order they were made in, not the setting. Two models of BERT-base that both keep the work took 53.51 and 53.49 ms, two that both do not 53.56 and 53.52. No training step takes longer.
- **The first prediction**, the model built and its steps compiled (the kept part's first run among them), each side in a process of its own, the least of two, in bfloat16:

    | Network | `"cuda"` | `"vulkan"` | `"webgpu"` |
    |---|---|---|---|
    | MobileNet-V3-small | 1,212 against 1,184 ms (+2.4%) | 667 against 653 ms (+2.2%) | 1,366 against 1,352 ms (+1.0%) |
    | EfficientNet-B0 | 1,496 against 1,465 ms (+2.1%) | 982 against 962 ms (+2.1%) | 1,808 against 1,704 ms (+6.1%) |
    | ResNet-18 | 1,066 against 1,053 ms (+1.2%) | 920 against 916 ms (+0.4%) | 1,182 against 1,149 ms (+2.8%) |
    | BERT-base | 5,412 against 5,376 ms (+0.7%) | 5,337 against 5,362 ms (−0.5%) | 5,951 against 5,920 ms (+0.5%) |
    | GPT-2 small | 22,650 against 22,610 ms (+0.2%) | 22,732 against 22,658 ms (+0.3%) | 23,351 against 23,582 ms (−1.0%) |

    EfficientNet-B0's on `"webgpu"`, four more runs each in turns, took 1,796 against 1,803 ms on average: its side without the work kept varies by 100 ms. The kept part's own compiling and first run take up to 2.8% more in bfloat16, and nothing measurable in float32, where a first prediction takes from 2.8% less to 2.2% more. On `"webgpu"`, the first measurement found bfloat16's first predictions 3 to 10% slower with the work kept. A run there waits for its plan's kernels, which compile in the background (`device.compiled()`), and the rest's plan was prepared only once the kept part had compiled and run, so the two parts' kernels compiled one after the other. The executable now prepares the rest's plan before the kept part runs (`executable/index.js`), and the two compile side by side, as WebGL's programs do: ResNet-18's first prediction took 1,162 to 1,177 ms against 1,146 to 1,158 without the work kept (three runs each), where it had taken 1,180 to 1,271 ms. The two sides compile the same kernels: EfficientNet-B0's first prediction asks for 189 WGSL sources with the work kept, 186 without. Building a model takes the same time either way.
- **Memory** held after the first prediction (`gw.memory()`), with the work kept against without, in bfloat16:

    | Network | `"vulkan"`, `"cuda"` | `"webgpu"` |
    |---|---|---|
    | MobileNet-V3-small | 600.2 against 598.9 MiB | 1,105.7 against 1,103.2 MiB |
    | EfficientNet-B0 | 1,339.1 against 1,334.2 MiB | 2,319.1 against 2,309.5 MiB |
    | ResNet-18 | 148.2 against 135.9 MiB | 183.4 against 158.8 MiB |
    | BERT-base | 754.3 against 596.4 MiB | 1,038.4 against 723.0 MiB |
    | GPT-2 small | 1,088.8 against 932.0 MiB | 1,568.8 against 1,252.8 MiB |

    The values kept are those that [the split keeps](#what-was-found-2026-12-29), less the casts that a prediction's plan held without them: BERT-base keeps 208.3 MiB of casts, and holds 157.9 MiB more. `"webgpu"` holds bfloat16 in 32 bits, so there they hold twice that. In float32 the memory held is the same within 0.1 MiB.

## Design

### Which work is kept

This is decided after the step's program is built and rewritten, before placement. An instruction belongs to the kept part when:

- each of its inputs is a constant, a variable that the step does not assign, or a result of the kept part; and
- its result has no batch dimension.

The values kept are those of the kept part that the rest of the step reads, fetches or assigns, with three exceptions:

- **A view** (a `passthrough`, such as a reshape) shares its input's memory. The rest of the step takes the view, of the kept value or of the variable itself.
- **Anything larger than the largest variable or constant it is worked out from**: a broadcast, a concatenation, an outer product, or int8 codes dequantized to float32. Keeping that last one would keep four times the memory that quantization saved. Such an instruction runs in the rest of the step, from its inputs kept.
- **`dim`**, which follows from shapes alone.

So no kept value is larger than the largest variable or constant it is worked out from. A weight rounded to bfloat16 and widened back to float32 is kept, though it is larger than the value rounded. A layer in bfloat16 does that for the work it calculates in float32, a batch normalization's. Step 5 found this: the rule first compared a value with the largest input of its instruction, which refused those widenings, 49 of MobileNet-V3-small's 103 units of work on its weights alone.

### The two parts

The kept part becomes a program of its own. It assigns each kept value to a variable of its own, with a name that no graph declares. The rest of the step reads each of those as a variable leaf, held plain (never packed). The leaf sits where the kept part computes it: on the device, or on the host for work that placement keeps there.

Each part is placed, fused and planned on its own. The kept part has no batch dimension, so one plan serves every batch size. The interpreter (`run()`) works everything out at every run, as the reference.

### Where the values are kept

The kept values live in a store of the device's own, of the kind a model's replica makes (`model/replica.js`): a `DeviceVariableStore` on a GPU, a `MemoryVariableStore` on `"wasm"`, a `VariableStore` on `"js"`. There is one such store per device, shared by the steps of every model on it. A run reads it together with the model's store, as one store (`LocalVariables`).

The kept part writes the values as a step assigns variables: in place where a fused unit on the device computes them, and as a copy otherwise (`in-place.js`). On `"wasm"` the values are in the device's own memory, so the rest of the step reads them where they are.

A kept value is named after what it is: its instructions, from the variables' names and the constants' contents. Two steps that work out the same value share it: a prediction's and an evaluation's cast of the same weight, or the cast that both of generation's steps read.

### When the values are worked out again

Every write to a variable gives it a new stamp, a number unique in the process. These are the writes:

- a store's `set()`, `setHost()`, `setDevice()` and `place()`;
- a host step's assignment in place (`host-in-place.js`), which writes the variable's memory without `set()`.

A kept value records the stamps of the variables it was worked out from. A run first waits for the steps before it that still have to assign those variables on the host (their tails: `tails.js`). Then it compares the stamps:

- Where each value's recorded stamps are the variables' stamps now, it takes the values.
- Otherwise it runs the kept part first, in its own turn on the device, and keeps the new values.

A run that comes with the same store as its last run, and whose values are still kept, compares nothing. A store that gives no stamps has its steps' kept parts run at every run.

### Memory

- **A write frees.** A write that replaces a stamp frees the values worked out from it: the store tells the device's record of kept values. So training holds none of the values that predictions kept. A run holds its values until it ends, so a write in the middle of a run frees them only afterwards.
- **A value that no step reads any more**, because its steps are disposed, is freed.
- **Counted.** The kept values are memory of the resource, counted by `gw.memory()`. A resource with a memory limit gives them up first where it needs the room, as it gives up a plan that was not used last (`memory-limit.js`).
- **A model in bfloat16** keeps each weight a second time, in half its bytes: GPT-2 small keeps 248 MB beside its 496. `compile.hoisting: false` turns the kept part off.

### What a step reports

`plan()` lists the kept part's units apart, as `kept` (where `nodes` lists the rest), and the memory its values take, as `keptMemory`.

## Steps

1. **The split** (`core/compiler/hoist.js`), with unit tests of its rules on small programs. Then count, for the zoo's networks, what a prediction, an evaluation and a training step would keep, in float32 and bfloat16: instructions, values and bytes. Done when the counts are recorded here. (Counted: [what the split keeps](#what-was-found-2026-12-29).)
2. **Stamps** in every store (`core/runtime/variables/stamps.js`), the assignment in place's write among them. `LocalVariables` and `RenamedVariables` give the stamps of the store under them. Unit tests. (Done: each store gives `stampOf()`, tells of a write in place (`written()`) and lets go of a value (`forget()`); tests in `tests/unit/core/variable-stores.test.js`.)
3. **The kept part on the CPU.** The executable gets its two parts (a compiled part of its own, `part.js`), plus the device's record of kept values and its store, the runs on `"js"` and `"wasm"`, `plan()`, and `compile.hoisting`. Unit tests on `"js"` and `"wasm"`:
    - bit for bit with the interpreter: batch normalization, a model in bfloat16, a frozen layer while training, phases, accumulation;
    - each kind of write;
    - two steps sharing values, a run with another store, an optimizer's averages;
    - freed at a write and at `dispose()`;
    - a memory limit, and `plan()`.

    Done when `npm test` passes. (Done: `part.js`, `kept-values.js` and `kept-work.js`; the tests in `tests/unit/compiler/kept-work.test.js` and `tests/unit/model/kept-work-models.test.js`, which step 5 joined with predictions after `setWeights()`, `importWeights()` and of a model imported from its file.)
4. **On devices with memory of their own** (`"webgpu"`, `"vulkan"`, `"cuda"`, WebGL): the tails, and a run's hold on its values. GPU cases go in a group of their own (`tests/cases/webgpu/kept-work.js`), run on the three backends in Node and in a browser, with WebGL's cases beside them. Done when the `gpu`, `vulkan`, `cuda` and `browser` categories pass. (Done. In WebKit the group's cases on the WebGL cases' own devices found their context lost: WebKit keeps a few contexts and loses the oldest, so the group comes before those that open contexts of their own, as the order of `tests/cases/webgl/index.js` says. A full run of `npm run test:all` then lost the devices of "webgl bytes" in WebKit, from the step cases on: WebKit counts the contexts of removed resources until they are collected, and the group's case of a resource of its own had opened one in each configuration before. That case now runs in the last configuration alone, after its cases on the configuration's devices (`ownResource`), and the WebGL cases pass in Edge, Firefox and WebKit.)
5. **Measured**, the kept part on and off in one process, by the clock:
    - generation per token, as above;
    - the zoo's predictions, evaluations and training steps, in float32 and in bfloat16;
    - the first run's time, and the memory held.

    (Done: [what was measured](#what-was-measured-step-5), with `tests/bench/zoo/zoo-hoisting.mjs`. It found two faults, both corrected: the rule refused a batch normalization's widened casts in bfloat16, and on `"webgpu"` a first run compiled the rest's kernels only after the kept part had run.)
6. **The documents**:
    - `compiler-and-runtime.md`, and the backends' documents where they differ;
    - `api.md`, and the declarations (`CompileOptions.hoisting`, `Plan.kept`, `Plan.keptMemory`);
    - the website's documentation of the compile options and of `plan()`.

    (Done: `compiler-and-runtime.md`, `webgpu.md`, `api.md` and `model.md`; the declarations; the website's pages on training faster, on models and on predictions; the compile options listed in `AGENTS.md`.)

## Decisions (proposed)

1. **What is kept.** Work on constants and on the variables a step does not assign, without views, without anything larger than the largest variable or constant it is worked out from, and without anything that has a batch dimension.
2. **Shared by every step on a device.** The kept values are variables of a store of the device's own, named after their work. If each step kept its own, a model in bfloat16 that predicts, evaluates and generates would keep its weights four more times.
3. **Stamps, and freed at the write.** A value is worked out again after a write because of its stamps, and is freed at the write itself.
4. **On every backend, the CPU's too.** There the values are the same bit for bit, and `npm test` covers the bookkeeping.
5. **The option is named `compile.hoisting`**, as `fusion` and `rewrites` name theirs. The kept part is what a compiler hoists out of a loop: the work that does not change from one run to the next. Default: true.
6. **The whole kept part runs again** when any of its values is out of date. `setWeights` on one layer works out all of a prediction's kept values again.

## Open questions

1. **Working out again only what changed**: the values whose weights were written, not the whole kept part.
2. **Folding a batch normalization into the convolution before it.** The kept part would work out the scaled weights and the bias, and a prediction would do no batch normalization at all. The convolutions finished by their groups already take most of that work in; what would remain is the per-channel reads.
3. **One kept part for several steps.** Today a prediction after training runs the prediction's kept part, and an evaluation then finds its values already kept where they are the same.

## Risks

- **Memory.** A model in bfloat16 keeps its weights' casts while it predicts. This is one copy per resource, freed by the first training step after; `compile.hoisting: false` avoids it.
- **A write that the stores do not see.** None was found: every write goes through a store (`setWeights`, files, replicas, the averages' views), and the device buffers of variables are written only by steps' assignments. A store that has no stamps (another instance's) runs its kept part at every run.
- **Tests that list a step's units** (`plan().nodes`) and tests that count a resource's memory change where a model has work on weights alone: with batch normalization, or in bfloat16.
- **The first run after a write** runs the kept part, as every run does now, plus the comparison of stamps.

## Not in this plan

- The interpreter, which stays the reference.
- A training step's own weights, which change at every step.
