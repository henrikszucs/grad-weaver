# Plan: Recurrent layers as one op (an LSTM's and a GRU's whole sequence on the GPUs)

**Status:** in progress: the owner asked on 2026-12-23 for this plan and for its start, after [the release was refreshed](2026-12-14-first-release.md#steps): a recurrent cell as one op, the open question that [the zoo's gaps](done/2026-12-21-zoo-gaps-and-float32.md#open-questions) (2) and [float32's products and attention](done/2026-12-21-float32-products-and-attention.md#open-questions) (1) put to them, the largest gap left beside PyTorch on the desktop. The [decisions](#decisions-proposed) stand as proposed until the owner changes them. Step 1 done (2026-12-23, [what was found](#step-1-measured-what-was-found-2026-12-23)): cuDNN runs a layer's whole sequence as one kernel, as the design does; the prototype, with its sums split, predicts the zoo's LSTM in 0.19 ms on `"cuda"` and 0.25 on `"webgpu"`, under cuDNN's 0.272, and in 0.35 on `"vulkan"`, where the layer as built today takes 1.3 to 3.7; its kernel keeps its weights in registers without spills. Next: step 2, the ops.
**Date:** 2026-12-23
**Related:** [the zoo's gaps](done/2026-12-21-zoo-gaps-and-float32.md) (Part 3 and its step 5: a time step's dispatches, the concat of 7 inputs a dispatch), [WebGPU's speed](done/2026-12-22-webgpu-speed.md) (step 3: slices read where they are used, which took the 999 copies of slices out of the LSTM's training step), [the model zoo](done/2026-12-20-model-zoo.md) (step 8: the LSTM and the GRU beside torch.nn's), [the time between kernels on `"vulkan"`](done/2026-12-22-vulkan-time-between-kernels.md) (what a dispatch costs there now), [the ops and layers plan](done/2026-12-07-ops-and-layers.md) ("Recurrent layers": why a layer is unrolled), attention (`src/ops/definitions/composite/attention.js`: an op of its own with a gradient op of its own, the pattern followed here).

## Goal

The zoo's LSTM and GRU (64 units, 200 time steps of 5 values, batch 32, `tests/zoo/`) beside torch.nn's, which call cuDNN, on the RTX 3090: a training step, then a prediction of the batch, in milliseconds, from the release's run (`tests/bench/baselines/2026-12-23-release-zoo.json`):

| | `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch (cuDNN) |
| --- | ---: | ---: | ---: | ---: |
| LSTM, float32 | 4.42 / 1.29 | 4.17 / 1.34 | 8.67 / 3.44 | 1.11 / 0.272 |
| GRU, float32 | 4.02 / 1.08 | 3.87 / 1.05 | 7.83 / 2.59 | 1.08 / 0.235 |
| LSTM, bfloat16 | 6.06 / 1.89 | 5.79 / 1.74 | 9.74 / 3.63 | 1.57 / 0.575 |
| GRU, bfloat16 | 6.49 / 1.83 | 4.96 / 1.34 | 10.2 / 3.82 | 1.48 / 0.543 |

On `"vulkan"` they take 3.6 to 3.8 times PyTorch's float32 step and 4.5 to 4.9 times its prediction, the largest gap left beside PyTorch on the desktop; `"webgpu"` takes twice `"vulkan"`'s step and 2.5 times its prediction. In bfloat16 every backend is slower than in float32, PyTorch's too ([step 6](#steps)).

A recurrent layer is unrolled when its graph is built (`src/layers/recurrent/recurrent.js`): the input's part of every gate is one product for all steps, but each time step is the state's product and the gates' element-wise work, and when training their gradients: 600 dispatches a prediction of the zoo's LSTM on `"vulkan"` (3 a time step) and 1,654 a training step (about 8), each waiting for the one before. This plan makes a layer's whole sequence one op, its decomposition today's cells, with a kernel on the GPUs that runs the time steps as a loop inside one dispatch.

**Done when** the zoo's LSTM and GRU train in at most 1.5 times PyTorch's step and predict in at most its time on `"cuda"` and `"vulkan"` in float32, and `"webgpu"` in at most 1.5 times `"vulkan"`'s, every backend's results held as the tests hold them today (the CPU's, which keeps the decomposition, bit for bit those of today in the forward pass); or what keeps them from it is measured and named.

## Where it stands (measured 2026-12-21 to 2026-12-23)

- **How a layer runs.** `unroll()` makes the input's part of every gate for all steps as one product, [batch, steps, gates · units]. Then each time step: its slice of that (read in place since WebGPU's speed, step 3), the state's product with the recurrent kernel ([batch, units] × [units, gates · units]), the gates' element-wise work (one or two fused kernels), with a mask a select; the outputs joined by a concat. The gradient is autodiff's of all of it in reverse: each time step's two products' gradients (the state's, and the recurrent kernel's, which a sum over the steps adds up), the element-wise gradients and the sums between them.
- **Dispatches** (`zoo-beside.mjs`, [WebGPU's speed, step 6](done/2026-12-22-webgpu-speed.md#steps)): the LSTM's prediction is 600 on `"vulkan"` and `"webgpu"`, 1.24 ms of the GPU on `"vulkan"` (2 µs a dispatch) and 1.51 on `"webgpu"`, by the clock 1.34 and 3.43 ms; its training step 1,654 on `"vulkan"` and 1,859 on `"webgpu"`, the GRU's 1,671 and 1,685. Most are small: before the slices were read in place, 3,222 of the LSTM's 3,424 dispatches of a step took less than 5 µs of GPU on `"vulkan"` ([the zoo's gaps, step 5](done/2026-12-21-zoo-gaps-and-float32.md#step-5-recurrent-layers-what-was-found-2026-12-21)).
- **What a dispatch costs.** On `"vulkan"` a step seen before is replayed from command buffers, so the host's recording is gone; what is left is the GPU's: each dispatch of a time step waits for the one before it (a barrier), and a small one takes a few µs. On `"webgpu"` each dispatch also costs the host about 3 µs through Dawn in Node ([WebGPU's speed](done/2026-12-22-webgpu-speed.md#what-is-left-measured-2026-12-23)): 600 dispatches are about 1.8 ms of the host for a prediction.
- **cuDNN**, which PyTorch's LSTM and GRU call, runs a layer's whole sequence as one kernel, forward and backward ([step 1](#step-1-measured-what-was-found-2026-12-23)), and predicts the LSTM's 200 steps in 0.272 ms and the GRU's in 0.235: 1.36 and 1.17 µs a time step, less than one of our dispatches takes; a training step's time steps take it about 5.5 µs each.
- **What the zoo's gaps left**: halving cuDNN's distance asked for a time step in one or two dispatches ([the zoo's gaps, step 5](done/2026-12-21-zoo-gaps-and-float32.md#step-5-recurrent-layers-what-was-found-2026-12-21)). A time step in one dispatch would still be 200 dispatches a prediction, each waiting for the one before: at the 2 µs a dispatch takes on `"vulkan"` today, 0.4 ms, more than cuDNN's whole prediction. Hence a whole sequence ([decision 1](#decisions-proposed)).

## Design

### One op for a whole sequence

- **The ops**: `lstm(projected, recurrent, mask, reverse, zeroMasked, activation, recurrentActivation)` and `gru(projected, recurrent, recurrentBias, mask, ...)`. `projected` is the input's part of every gate with its bias, [batch, steps, gates · units], as `unroll()` makes it today (one product for all steps, kept outside the op: a large product, which the products' kernels run well); `recurrent` the recurrent kernel [units, gates · units]; a GRU's `recurrentBias` the state's bias of `resetAfter` (null for none); `mask` [batch, steps] of bools, or null. `reverse` reads from the last step (`goBackwards`), `zeroMasked` gives a masked step zeros for its output (Bidirectional's sequences), and the activations are names the kernels know (`"tanh"`, `"sigmoid"`, and the few others step 5 takes).
- **The result**: [batch, steps, states · units], each step's states in the order read (the output, and an LSTM's cell after it), from which the layer cuts its sequence, its last output and its states, slices read in place. One result, since a kernel has one (attention's gradient packs its three likewise).
- **The layer** emits the op where its cell has the activations the op knows; with a function of the user's own it unrolls as today. A GRU without `resetAfter` unrolls too, until step 5 says otherwise.
- **The decomposition is today's cells**, the same ops in the same order, moved where the layer's `unroll()` and the op share them: every backend without a kernel (`"js"`, `"wasm"`, WebGL's) computes what it computes today, bit for bit, which a test checks.
- **The gradient**: `lstmGrad(projected, recurrent, mask, result, gradient, ...)` and `gruGrad`, the gradient of `projected`, [batch, steps, gates · units], which is the gradient of every gate's sum. What is not sequential stays outside, in the rule, as ordinary ops: the recurrent kernel's gradient as one product for all steps (the states before each step, [batch · steps, units], transposed, times the gates' gradients), and the input's kernel's and the bias's from `projected`'s, as today. The op's decomposition recomputes the gates from the result's states (one product for all steps, as attention's gradient recomputes its weights), then walks the steps from the last: each state's gradient from the output's and the next step's gates' gradients times the recurrent kernel transposed, and the gates' gradients from it.
- **What the CPU's training gives changes**: the recurrent kernel's gradient is summed by one product, no longer as a sum of a product a step, so its float32 roundings differ from today's ([risks](#risks)). The forward pass, predictions and every result of a backend that keeps the decomposition's forward pass do not.

### The kernel: a sequence in one dispatch

- **A workgroup per sample**: samples do not depend on each other, so no workgroup ever waits for another (neither WebGPU nor Vulkan promises that workgroups run together, so a barrier across workgroups is not an option). Its invocations take the gates' columns: each keeps its column of the recurrent kernel in registers (units numbers), reads the state from workgroup memory, adds its product to its part of `projected`; a barrier; an invocation a unit makes the states from its gates, writes them to the result and to workgroup memory; a barrier; the next step. The zoo's LSTM's 200 time steps are then 400 barriers inside one dispatch, where they are 600 dispatches today.
- **The gradient** is the same loop in reverse: the gates' values recomputed before it (a product for all steps), each step's gates' gradients from them and the state's gradient, the state's gradient for the step before as the gates' gradients times the recurrent kernel transposed, each invocation a unit keeping its row of the recurrent kernel.
- **Sizes**: gates · units invocations fit WebGPU's least limit of 256 a workgroup for an LSTM of up to 64 units and a GRU of up to 85; beyond, an invocation takes several columns, and a column longer than the registers hold is read from workgroup memory or from memory (the caches) each step: measured in step 4. A shape no kernel takes runs the decomposition, as today.
- **A long sequence is cut into parts** of so many steps a dispatch, its states carried in memory between them, so that no dispatch runs past a driver's timeout (Windows' 2 seconds).
- **One template** for both cells and both directions, written in WGSL for `"webgpu"` and built for `"vulkan"` and `"cuda"` through `shaderFor()`, as every shader of `src/backend/webgpu/shaders/`.
- **Few samples leave the GPU mostly idle**, a multiprocessor a sample: a sample's time steps are what take long, and they are sequential however many multiprocessors wait.

### Where it runs

- `"webgpu"`, `"vulkan"` and `"cuda"`: the kernels, float32 first, 16-bit in step 6.
- `"js"`, `"wasm"`, `"webgl2"` and `"webgl"`: the decomposition, as today (`"wasm"`'s speed is not chased; WebGL's kernels stay those of the ops).
- **Generation's decoding pass** (`decode()`, a step at a time) keeps its cell: a step is not a sequence.

## Steps

Each step ends with its tests, declarations and documents.

1. **Measured**: the zoo's LSTM and GRU on `"cuda"`, `"vulkan"` and `"webgpu"`, a training step and a prediction: their dispatches by kernel and their GPU time (`zoo-kernels.mjs`, `zoo-beside.mjs`); and a prototype of the forward pass's kernel at the zoo's shapes (the LSTM's 64 units and 200 steps, batch 32), its WGSL run on `"vulkan"` and `"webgpu"` by a script of `tests/bench/kernels/`, beside the time steps' dispatches it would replace. **Done when** the numbers are here and confirm the design, or change it before any op is defined.
2. **The ops**: `lstm`, `gru`, `lstmGrad` and `gruGrad`: definitions, decompositions, gradient rules and declarations; the layers emit them. Tests: their rules (`graph.test.js`), values (`kernels.test.js`), numerical gradients (`autodiff.test.js`), conformance cases, and on the CPU a model's predictions bit for bit today's; models saved before load and give the same results.
3. **The forward kernel** on the GPUs, float32: the GPU cases and the conformance sweep on `"webgpu"`, `"vulkan"` and `"cuda"`; the zoo's predictions measured.
4. **The gradient's kernel**, float32; larger layers (several columns an invocation, the recurrent kernel from memory); a long sequence in parts. The zoo's training measured.
5. **The rest of the layers' options**: masks, `goBackwards`, Bidirectional, a GRU without `resetAfter`, the activations beside tanh and sigmoid: each in the kernels, or left to the decomposition, by what it costs.
6. **16-bit**: a precision plan's bfloat16 and float16 recurrent layers, their products in the dtype as today and the sums in float32, on the op.
7. **Measured again**: the goal's table beside PyTorch the same hour, the zoo's tests on every backend; the documents: the ops on the website's Ops pages, the LSTM's and the GRU's rows on its Layers pages, `npm run features`, `api.md`, the speed comparison's real networks.

### Step 1: measured, what was found (2026-12-23)

- **cuDNN runs a layer's whole sequence as one kernel** (`torch.profiler` on the zoo's layers, PyTorch 2.14.1, the same GPU): an LSTM's prediction is 7 kernels and 143 µs of the GPU, 122 µs of it one persistent kernel for the 200 time steps (`RNN_blockPersist_fp_LSTM<float, float, float, 64>`), 12 µs the input's product (`ampere_sgemm_128x32_tn`); its training step 40 kernels and 471 µs, the sequence forward (122 µs) and backward (`RNN_blockPersist_bp_LSTM_FMA`, 117 µs) each one kernel, an element-wise kernel after the backward one (60 µs) and the weights' gradients as products. The GRU's: 7 kernels and 122 µs (its sequence 91 µs), 39 kernels and 478 µs (backward 143 µs, element-wise 89 µs). This plan's design is what cuDNN does.
- **The prototype** (`tests/bench/kernels/recurrent-sequence.mjs`: an op of its own, the forward pass of the [design](#the-kernel-a-sequence-in-one-dispatch), a workgroup a sample, 256 invocations a column of the gates each, its column of the recurrent kernel in registers, two barriers a time step), beside the layer as built today from the same weights, a prediction of the zoo's LSTM's shape by the clock, each backend in a process of its own:

    | ms a prediction | the layer as built today | one dispatch | the variant below | PyTorch (cuDNN) |
    | --- | ---: | ---: | ---: | ---: |
    | `"cuda"` | 1.30 to 1.33 | 0.212 to 0.215 | 0.191 | 0.272 |
    | `"vulkan"` | 2.06 to 2.13 | 0.520 | 0.352 | |
    | `"webgpu"` | 3.49 to 3.74 | 0.30 to 0.31 | 0.245 | |

    Its predictions part from today's by at most 3.7e-8 on every GPU backend and 4.5e-8 on lavapipe, of values up to 0.094: float32's rounding. Its dispatches (`--profile`): 5 a prediction where today's are 600; the sequence's kernel takes 162 µs of the GPU on `"cuda"` (0.81 µs a time step) and 387 µs on `"vulkan"`, the same WGSL through NVIDIA's Vulkan compiler.
- **Registers** ([risks](#risks)): `ptxas -v` (`sm_86`) on the prototype's PTX (`--ptx`): 128 registers, no spills; the column of 64 numbers stays in registers on `"cuda"`.
- **A variant**, tried in a copy: the state's product as four sums (`fma()`, each a quarter of the units), added at the end, and the next time step's part of the input loaded during the step: the sequence's kernel 139 µs on `"cuda"` (cuDNN's 122) and 225 µs on `"vulkan"`; the predictions of `"cuda"` and `"webgpu"` under PyTorch's, `"vulkan"`'s 1.3 times it. One sum made the product a chain of 64 dependent additions a time step, and our PTX rounds each multiplication and addition (`.rn`), which `ptxas` then keeps apart (88 `FMUL` and 77 `FADD`, against 64 `FFMA` and 16 `FADD` with `fma()`).
- **What is left of a time step** (0.70 µs on `"cuda"`): its arithmetic is no longer most of it, but its two barriers, and the second phase, the states made from the gates, run by 64 of the 256 invocations while the others wait. Step 3 tries the gates of a unit side by side in a subgroup, which joins them by subgroup operations instead of workgroup memory: one barrier a time step where subgroups are.
- **Timing**: in one process, `"cuda"` timed after a long run of `"vulkan"` is slower (the layer as built today 1.88 ms against 1.30; `zoo.mjs lstm --backends vulkan,cuda`'s prediction 2.18 ms against 1.29): each backend is timed in a process of its own.
- **The design stands**; the kernel takes the variant's sums and the load ahead from step 3 on.

## Decisions (proposed)

1. **A whole sequence, not a cell.** A cell as one op would still be a dispatch a time step, 200 a prediction, each waiting for the one before ([above](#where-it-stands-measured-2026-12-21-to-2026-12-23)); the time steps as a loop inside one dispatch take that away.
2. **Only what is sequential goes into the op.** The input's product for all steps stays outside, as today, and so do the weights' gradients (one product each).
3. **The gradient is an op of its own**, from the forward pass's result, the gates recomputed by one product, as attention's gradient recomputes its weights; nothing else is kept between the passes.
4. **The decomposition is today's cells**: what the CPU computes in a forward pass does not change by a bit.
5. **Activations by name**: the op takes those its kernels know; a layer with a function of the user's own is unrolled, as today.
6. **No new kernel on the CPU or WebGL**: the decomposition runs there, as today.
7. **The ops are public**, as `attention` and `attentionGrad` are: in the op builder's declarations (`src/types/ops.d.ts`) and the website's Ops pages, so that a layer of one's own can emit them. Step 2 changes the declarations.

## Open questions

1. **SimpleRNN** as an op too: one gate, the same template. Not in the zoo; cheap once the template stands.
2. **Stacked layers**: cuDNN runs a stack's layers as a wavefront, a layer's step beside the next layer's step before it. Only if step 7 finds a stack's layers waiting on each other.
3. **A Bidirectional layer's two directions in one dispatch** (a workgroup each): in step 5, if the two dispatches are worth joining.

## Risks

- **Registers**: a column of 64 numbers an invocation, in a loop unrolled by the shader's constant size, must stay in registers through Dawn's and the WGSL compiler of `"vulkan"` and `"cuda"`; a spill makes each step read memory. On `"cuda"` it does (128 registers, no spills: [step 1](#step-1-measured-what-was-found-2026-12-23)); NVIDIA's Vulkan compiler and Dawn do not tell, and their times are the measure.
- **A barrier in a loop**: WGSL allows `workgroupBarrier()` where the loop's bounds are uniform, which the steps' count is; a mask decides values, not control flow.
- **The CPU's training results change** where the recurrent kernel's gradient is summed otherwise: tests that pin a recurrent model's values after training get them again, held to the numerical gradient and to PyTorch's, as the zoo holds them.
- **Long dispatches**: a sequence of many steps in one dispatch could run past a driver's timeout; the parts of [the design](#the-kernel-a-sequence-in-one-dispatch) bound it.

## Not in this plan

- Recurrent layers on the CPU (`"wasm"`'s speed is not a priority) and on WebGL.
- Attention, convolutions and the other ops of the zoo's slower networks (the U-Nets: [Winograd](done/2026-12-21-float32-products-and-attention.md#open-questions), the owner's).
