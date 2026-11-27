# Plan: Core architecture (operations, backends, hardware-specific optimization)

**Status:** Proposed, nothing implemented yet
**Date:** 2026-11-27
**Related:** [desktop-gpu-acceleration.md](desktop-gpu-acceleration.md). That plan's Phase 0 is designed in detail here; where the two differ, this plan takes precedence.

## Goal

Define how GradWeaver represents computation so that:

- a model is defined, trained, saved and exported once, independent of hardware;
- every backend (JS/CPU, WebGL, WebGPU, CUDA, ROCm, remote) runs the same models, for training as well as inference (inference-only backends are out of scope);
- hardware-specific optimizations can be added later, by us or by third parties, without changing models or user code;
- saved models keep working across library versions and devices.

## Short answers

- **Do we need a separate model for every hardware?** No. A model is a hardware-neutral graph plus weights. Each resource gets its own compiled *executable*, built and cached automatically from the same model. See [Compilation pipeline](#compilation-pipeline).
- **How do we stay hardware-agnostic?** User code and saved models only refer to *ops* from a versioned op set. Hardware is chosen only through `resources`, at compile time. See [Graph IR](#graph-ir).
- **How does a hardware-specific optimization replace an existing op?** Either register a faster *kernel* for the same op (chosen by constraints and cost), or register a *rewrite rule* that replaces a group of ops with one fused op. Models do not change. See [Hardware-specific optimization](#hardware-specific-optimization).
- **What if a backend lacks an op?** The compiler breaks the op into simpler ops. If that is not possible, the fallback policy applies (an error by default), at compile time, never partway through training. See [When a backend lacks a kernel](#when-a-backend-lacks-a-kernel).
- **Who writes gradients for optimized kernels?** Nobody, per kernel. Gradients are defined once per op as more ops, so every kernel of that op gets them. See [Automatic differentiation](#automatic-differentiation).
- **How do we know an optimized kernel is correct?** Every kernel is tested against the JS reference kernel, and every fused op against the simpler ops it replaces, by one shared conformance suite. See [Testing](#testing).
- **Are results identical on every device?** Starting weights are. Training results agree within tolerances, not bit for bit. See [Numerics and determinism](#numerics-and-determinism).
- **Can one model train on mixed hardware?** Yes, with data parallelism: the same graph is compiled for each resource. See [Multiple resources](#multiple-resources).
- **How do saved models stay compatible?** They store the graph with op names and versions, plus weights in a canonical layout, and never anything backend-specific. See [Compatibility](#compatibility).
- **Must every backend support training?** Yes. Inference-only backends are out of scope.
- **How is memory freed?** You free only the tensors you create or receive, with `dispose()` or a `using` declaration; the library frees everything else. See [Memory and dispose](#memory-and-dispose).
- **Which data types are supported?** Any registered dtype, including 4-bit, 8-bit, block-scaled and arbitrary-precision formats. A separate precision optimizer suggests the narrowest dtypes that keep a model accurate. See [Data types](#data-types) and [Precision optimization](#precision-optimization).

## Terms

- **Op:** a hardware-neutral operation definition, such as `matmul` or `relu`: its inputs, attributes, output shape rule, gradient, and optionally how to express it with simpler ops. Ops say *what* is computed.
- **Kernel:** one backend's implementation of one op, such as a WGSL `matmul` for WebGPU. Kernels say *how*. One op can have several kernels, even on the same backend.
- **Backend:** the implementation of one `protocol` (`"js"`, `"webgpu"`, `"cuda"`, ...): device management, memory and kernels.
- **Resource:** a configured device registered with `backend.addResource`, such as "the first CUDA GPU".
- **Graph:** the model as a network of op nodes; this is the IR (intermediate representation).
- **Executable:** a graph compiled for one resource: chosen kernels, memory plan and prepared weights.

## Overview

```
 User code                 layers, losses, metrics, optimizers (public API)
     |  layers describe themselves with ops
     v
 Graph IR                  hardware-neutral; saved, exported, versioned
     |  compiled once per resource, then cached
     v
 Compiler (core)           autodiff -> rewrites -> lowering -> layout/precision
     |                     -> kernel selection -> memory plan
     |                     uses: op registry, kernel registry, backend capabilities
     v
 Executable per resource   runs on that resource's device
```

Everything above the compiler is identical for every device. Everything hardware-specific lives in kernels, rewrite rules and backend capabilities. These are registered with the library, never stored in models.

## Graph IR

- A graph is a list of nodes. Each node has an op name, op version, inputs, attributes, and output shapes and dtypes inferred from the op's shape rule.
- Layers do not execute anything. Every layer, built-in or custom, implements one method that emits ops through a symbolic builder:

  ```js
  class Swish extends gw.layers.Layer {
      call(x, ops) {
          return ops.mul(x, ops.sigmoid(x));
      }
  }
  ```

  `Dense` is `matmul` + `add` + activation; `Flatten` is `reshape`. Because layers are made only of ops, every layer runs on every backend that supports those ops, including custom layers nobody wrote kernels for.
- Losses, metrics and optimizer update rules are expressed in ops too. A whole training step (forward, loss, backward, weight update) is therefore one graph that runs on the device.
- **Shapes:** the batch dimension is symbolic; all other dimensions are static. Executables are compiled per distinct shape signature and cached.
- **Layout:** each op fixes the logical layout of its inputs (see [open question 1](#open-questions)). Backends may use other physical layouts internally.
- **Dtypes:** every tensor in the graph has a dtype; see [Data types](#data-types).

## Data types

Data types are not a fixed list. Like ops and kernels, they are registered, so new formats can be added by us or by plugins without changing the core. That includes 4-bit, 8-bit, block-scaled and arbitrary-precision formats.

A dtype definition describes:

- **Storage:** bits per element. Block-scaled formats also give a block size and a scale dtype; for example, MXFP4 stores blocks of 32 four-bit values that share one 8-bit scale.
- **Value format:** for floats, the exponent bits, mantissa bits, and whether infinity and NaN exist (this is what distinguishes FP8 E4M3 from E5M2); for integers, whether they are signed. Formats that these parameters cannot describe provide their own codec.
- **Reference codec:** JavaScript code that converts values exactly to and from the host representation. The `"js"` backend and the tests use it.

```js
gw.dtypes.define({
    "name": "float4_e2m1",
    "bits": 4,
    "kind": "float",
    "format": { "exponentBits": 2, "mantissaBits": 1, "infinity": false, "nan": false }
    // Standard float and integer formats get a generated codec; others pass "encode" and "decode".
});
```

Candidate built-in dtypes: `float32`, `int32` and `bool` first; then `float16`, `bfloat16`, `float64`, `int8`, `uint8`, FP8 (E4M3, E5M2) and 4-bit formats (FP4 E2M1, INT4, NF4).

**Host representation:** where JavaScript has a matching typed array (`Float32Array`, `Float64Array`, `Float16Array`, `Int8Array`, ...), tensors use it. Everything else (sub-byte formats, FP8, bfloat16, block-scaled formats, and formats wider than 64 bits) is packed into a `Uint8Array` and interpreted through the dtype. `tensor.data()` returns the host representation; `tensor.data("float32")` converts.

**Arbitrary precision:** a format such as a 256-bit float is a registered dtype whose codec and kernels do the arithmetic in software. It runs only where kernels exist for it, which will usually mean only `"js"`.

**Three dtypes per computation:**

- the *storage dtype*: how a tensor is kept in memory (e.g. weights in `float4_e2m1`);
- the *compute dtype*: what a kernel calculates in (e.g. `float16`);
- the *accumulation dtype*: what sums are kept in (e.g. `float32` inside a `matmul`).

Kernels declare which combinations they support. The compiler inserts conversions where needed (e.g. float4 weights converted to float16 before a `matmul`), so a device with no 4-bit kernel can still run a 4-bit model.

**Conversion rules:**

- The compiler may convert to a wider dtype automatically: float4 storage to float16 compute, or float16 to float32 on a device without float16 support (with a warning).
- It never silently computes in a narrower dtype than the model asks for. If no kernel on the device can compute at the requested precision (for example float64 on WebGPU, which has no 64-bit floats), the [fallback policy](#when-a-backend-lacks-a-kernel) applies.

**Training with narrow dtypes:** a typical weight update is smaller than the gap between two neighbouring 4-bit values, so updating 4-bit weights directly would lose most updates. Training therefore keeps *master weights* and optimizer state in a wider dtype (`float32` by default), and uses the narrow dtype for the forward and backward computation. Gradients pass through the rounding step as if it were not there (the "straight-through estimator"). This is how quantization-aware training works.

**Mixing dtypes:** when an op combines different dtypes (e.g. `float16` and `float32`), a promotion rule picks the result dtype. How custom dtypes take part in promotion is [open question 7](#open-questions).

## Op registry

Each op is defined once, in `src/ops/definitions/`:

```js
gw.ops.define({
    "name": "denseRelu",
    "version": 1,
    "inputs": ["x", "kernel", "bias"],
    "shape": ([x, kernel]) => [x[0], kernel[1]],        // output shape from input shapes
    // How to express this op with simpler ops: used for fallback, testing and gradients.
    "decompose": (ops, [x, kernel, bias]) => ops.relu(ops.add(ops.matmul(x, kernel), bias))
    // Optional "grad": a custom gradient. Without it, the gradient of the decomposition is used.
});
```

Rules:

- **Primitive ops** (`matmul`, `add`, `exp`, `reduceSum`, `reshape`, ...) have no decomposition and must have a JS reference kernel.
- **Composite ops** (`denseRelu`, `softmax`, `attention`, ...) must have a decomposition. They exist so that backends can implement a common group of ops as one faster kernel.
- Every op must run on the `"js"` backend, through its reference kernel or its decomposition. That guarantees every graph runs somewhere and gives the tests a reference.
- Changing what an op computes means adding a new version; old versions stay loadable (see [Compatibility](#compatibility)).

## Kernel registry

Backends and plugins register kernels:

```js
gw.backend.registerKernel({
    "op": "matmul",
    "backend": "webgpu",
    "name": "webgpu.matmul.subgroupTiled",
    "dtypes": ["float16", "float32"],
    "requires": ["subgroups"],                                        // device features
    "supports": (node, device) => node.inputs[0].shape[1] % 8 === 0,  // shape/attribute limits
    "cost": (node, device) => { /* estimated time; lower wins */ },
    "create": (node, device) => { /* compile the shader, return { run(inputs, outputs) } */ }
});
```

For each node, kernel selection keeps the kernels that match the target backend, dtypes, device features and `supports`, then picks the lowest `cost`. Ties are broken by registration order, so selection is deterministic. Users can override the choice for debugging and inspect the result:

```js
const model = await gw.model.create({
    /* ...existing options... */
    "compile": { "kernels": { "matmul": "webgpu.matmul.naive" } }
});
console.table(model.plan("gpu0"));  // node -> chosen kernel, dtype, layout
```

Later, autotuning can replace estimated cost with measured time, cached per device and shape.

### Backends that take whole subgraphs

Some backends work better when given a whole subgraph than single kernels: libtorch, CUDA graphs, or a remote server. Such a backend implements `claim(graph, device)`, which returns the subgraphs it can run as one unit. The compiler hands those to the backend and selects kernels for everything else. ONNX Runtime's execution providers work the same way. This replaces the `compile(graph)` / `run(op)` sketch in the [GPU plan](desktop-gpu-acceleration.md#backend-module-interface-internal).

## Compilation pipeline

Compilation is split into a cheap planning part and an expensive preparation part:

- `model.create()` runs steps 1–6 for every resource in `resources`, so a missing kernel or unsupported dtype fails there, with a clear message.
- Steps 7–8 (creating kernels, such as compiling shaders, and uploading weights) run on first use of each graph: the training graph on the first `fit`, the inference graph on the first `predict` or `evaluate`.
- Results are cached. The cache key includes the graph hash, op versions, backend, device identity, precision policy and the set of registered kernels and rewrites; changing any of them recompiles.

Steps:

1. **Build the step graph:** forward graph, loss and metrics; for training, also the backward graph ([autodiff](#automatic-differentiation)) and the optimizer updates.
2. **Simplify:** fold constants, remove unused nodes, merge duplicate nodes.
3. **Rewrite:** apply registered rewrite rules, e.g. `matmul` + `add` + `relu` → `denseRelu`, but only where the target resource has a kernel for the replacement.
4. **Lower:** replace every composite op that has no kernel on the target with its decomposition, repeatedly, until each node has a kernel or is primitive.
5. **Layout and dtypes:** insert layout conversions where kernels need another physical layout, and remove redundant ones. Apply the precision plan, and insert dtype conversions where a kernel computes in a different dtype than a tensor is stored in (e.g. float4 weights converted to float16), following the [conversion rules](#data-types).
6. **Select kernels** (see above), or let subgraph backends `claim` their part.
7. **Plan memory:** compute how long each tensor lives and reuse buffers; update in place only where the kernel declares it safe.
8. **Prepare weights:** upload them and, if a kernel asks, repack them into its preferred layout. The canonical copy is what gets saved and exported.

## Hardware-specific optimization

This is how somebody with a faster implementation for particular hardware adds it, without touching any model:

| The optimization covers | Mechanism | Example |
|---|---|---|
| One existing op, faster on some devices | Register another kernel for the op, with `requires`/`supports` limits and a lower `cost` | Tensor-core `matmul` for float16 on CUDA |
| Several ops that run faster as one kernel | Define a composite op with a decomposition, register a kernel for it, and register a rewrite rule that finds the pattern | `matmul` + `add` + `relu` → `denseRelu`; attention → flash attention |
| A different memory layout | The kernel declares its preferred layout; the compiler inserts conversions and repacks weights once (step 8) | NHWC convolutions on GPUs that prefer them |
| A whole-graph engine | The backend implements `claim` | libtorch, CUDA graphs |

Rewrite rules are registered like kernels:

```js
gw.compiler.registerRewrite({
    "name": "fuse-dense-relu",
    "replacement": "denseRelu",
    // Return { inputs, attrs } if `node` starts the pattern, otherwise null.
    "match": (node, graph) => null
});
```

Consequences:

- Installing an optimization package (say `@vendor/gradweaver-nvidia-kernels`) changes speed only. Results stay within tolerance, and saved models are unaffected.
- A model trained on one device loads on any other; the new device compiles its own executable.
- A composite op is a contract: any kernel for it must match its decomposition, which the conformance suite checks.

## Precision optimization

A separate component, to be designed in its own plan, helps choose dtypes that make a model smaller and faster while keeping it accurate:

- **Inputs:** a trained model, a dataset for calibration and validation, the target resources, and a goal, such as "at most 0.5% lower accuracy" or "at most 50 MB".
- **Analysis:** the value range of each tensor; how much the loss and metrics change when each tensor is stored in a narrower dtype; and which dtypes have fast kernels on the target devices (from the kernel registry).
- **Output:** a *precision plan*: a dtype for each weight and activation, which users can inspect and edit before applying it.
- **Applying the plan:** convert directly (post-training quantization), or fine-tune with the plan active (quantization-aware training). Because every backend supports training, fine-tuning is available everywhere.

```js
const plan = await gw.precision.suggest(myModel, {
    "data": valDataset,
    "resources": ["gpu0"],
    "goal": { "maxMetricDrop": 0.005 }
});
await myModel.applyPrecision(plan, { "finetune": { "data": trainDataset, "epochs": 1 } });
```

The core only provides what this component builds on: the dtype registry, a dtype on every tensor in the graph, conversion ops, and master weights.

## When a backend lacks a kernel

At compile time, never partway through training:

1. Lower the op into simpler ops (pipeline step 4).
2. If that is not enough, apply the fallback policy, set per model in `compile.fallback`:
   - `"error"` (default): fail with a message naming the missing ops and the backend.
   - `"resource:<id>"`: run the unsupported subgraphs on another resource, usually `"js"`, with explicit transfers between devices. Slow, so only on request.

## Automatic differentiation

- Autodiff works on the graph, not on kernels. Each op defines its gradient as a function that emits more ops. The backward graph then goes through the same rewrites and kernel selection as the forward graph.
- A composite op without a custom `grad` gets the gradient of its decomposition. An optimized composite op may still provide a custom `grad`, often another composite op (e.g. `flashAttentionBackward`), for speed.
- Kernel authors therefore never write gradients, unless they choose to optimize the backward op as well.

## Numerics and determinism

- **Initializers** run on the CPU with a seeded, counter-based random generator (such as Philox) and upload the result, so starting weights are identical on every device.
- **Training randomness** (dropout, shuffling) uses the same counter-based generator, implemented identically by every backend, so it matches across devices for the same seed.
- **Results** are not bit-identical across devices, because summation order and float16 rounding differ. The conformance suite defines tolerances per op and dtype. A deterministic mode (fixed summation order) can come later.
- **Precision:** the compiler may compute in a wider dtype than requested (e.g. float32 when a device lacks float16), with a warning, but never in a narrower one. See [Data types](#data-types).

## Multiple resources

By default, `resources: ["gpu0", "gpu1"]` means data parallelism. Each resource gets its own executable from the same graph and processes part of each batch. Gradients are averaged, in canonical dtype and layout, before the weight update.

Because every executable comes from the same graph, the resources can use different backends, such as a laptop's WebGPU and a desktop's CUDA through the [remote resource](desktop-gpu-acceleration.md#phase-4-remote-resource-with-distributed-training).

Model parallelism (placing layers on different resources) can come later, as a placement attribute on nodes, with the compiler inserting transfers between devices.

## Memory and dispose

JavaScript's garbage collector cannot see GPU memory, so device memory must be freed explicitly. Most tensors never reach user code, though. An executable owns the weights, gradients, optimizer state and intermediate results, and its memory plan reuses their buffers. Dataset batches are created and freed inside `fit` and `evaluate`. So `dispose` matters only at the edges.

**Ownership rule:** you own every tensor you create (`new Tensor(...)`) or receive (such as the result of `predict`). The library owns everything else and frees it itself.

| Object | Holds | Freed by |
|---|---|---|
| Tensor | a host copy and/or a copy on each device it was used on | `tensor.dispose()`, or a `using` declaration |
| Model | weights, optimizer state and executables on every resource | `await model.dispose()`, or an `await using` declaration |
| Resource | the device and everything on it | `await gw.backend.removeResource(id)` |

Tensors implement `Symbol.dispose` and models implement `Symbol.asyncDispose`, so JavaScript's `using` declarations free them at the end of a block, even when an error is thrown:

```js
for (const image of images) {
    using input = new gw.data.Tensor(image, [1, 128]);
    using output = await myModel.predict(input);
    console.log(await output.data());
}   // input and output are freed here
```

`using` works in Node 24 and current Chromium-based browsers; `dispose()` works everywhere.

Rules:

- `dispose()` may be called more than once. Using a disposed tensor throws an error; in debug mode, the error says where the tensor was disposed.
- A tensor created from host data keeps its host copy, so it survives `removeResource` and can be uploaded to another device. A tensor that exists only on a removed device becomes disposed.
- **Safety net:** a `FinalizationRegistry` frees the device memory of tensors that are garbage-collected without being disposed. In debug mode it also warns, with the stack trace of where the tensor was created. It is only a safety net: the garbage collector does not know about GPU memory pressure, so it may run too late.
- `gw.memory()` reports live tensors and bytes per resource. Tests use it for leak checks.
- A scope helper like TensorFlow.js's `tf.tidy` is only needed if eager mode is added ([open question 2](#open-questions)), because only eager code creates many temporary tensors in user code.

## Compatibility

- **Op versions:** each op has a version, and a saved model records the version of every op it uses. When an op's meaning changes, a new version is added and the old one kept, or upgraded by a registered adapter. ONNX operator sets work this way.
- **Saved models** contain the graph, op versions, weights in canonical layout and the GradWeaver version. They contain no kernel names, device data or repacked weights. Executable caches are stored separately and can always be thrown away.
- **Dtypes in saved models:** each dtype is recorded by name and definition version. Standard float and integer formats are fully described by their parameters, so they load anywhere; dtypes with a custom codec need their plugin installed.
- **Export** (e.g. to PyTorch) maps each op to the target's operator. A composite op without a mapping is exported through its decomposition.
- **Backend and plugin packages** declare which version of the internal backend interface they implement. The core refuses to load an incompatible version and says why.
- **Public vs internal:** layers, model, data, `ops.define`, `registerKernel` and `registerRewrite` are public API and follow semantic versioning from 1.0. Everything under `src/core/` is internal.

## Testing

- **Conformance suite**, exported so plugin authors can run it on their kernels:
  - every kernel on every available backend vs. the JS reference, with randomized shapes, within tolerance;
  - every composite-op kernel vs. its decomposition;
  - every gradient vs. numerical finite differences.
- **Model tests:** the README example trains on every available backend, and the loss after N steps agrees across backends within tolerance.
- **Leak checks:** no device allocations remain after each test.

## Public API changes

Proposed additions to `src/index.d.ts`, on top of those in the [GPU plan](desktop-gpu-acceleration.md#phase-0-core-prerequisites) (`Tensor.data()`, `Tensor.dispose()`, extended `ResourceOptions`, `backend.removeResource`):

- `Layer.call(inputs, ops)`, implemented by every layer, including custom ones.
- `gw.ops.define(definition)` for new ops.
- `gw.backend.registerKernel(kernel)` and `gw.compiler.registerRewrite(rule)` for optimizations.
- A `compile` option for `model.create()`: `kernels` overrides, `fallback`, `precision`.
- `model.plan(resourceId)` to show the chosen kernels.
- Dtypes: `new Tensor(data, shape, { "dtype": "float16" })`, `tensor.dtype`, `tensor.data(dtype?)`, and `gw.dtypes.define(definition)`.
- Memory: `Symbol.dispose` on tensors; `model.dispose()` and `Symbol.asyncDispose` on models; `gw.memory()`.
- Later, from [precision optimization](#precision-optimization): `gw.precision.suggest()` and `model.applyPrecision()`.

## Proposed source layout

```
src/
  index.js                 public entry (gw)
  core/
    tensor.js, dtype.js
    graph/                 IR, op builder, shape inference, serialization
    compiler/              autodiff, rewrites, lowering, layout, kernel selection, memory plan
    runtime/               executables, transfers between devices, compile cache
  ops/
    definitions/           op definitions
    reference/             JS reference kernels (used by the "js" backend)
  backend/
    registry.js            addResource, removeResource, registerKernel, backend loading
    js/  webgpu/  webgl/
  layers/  initializers/  losses/  metrics/  optimizers/  data/  model/
```

The existing empty folders `src/losses/`, `src/model/` and `src/ops/` fit this layout.

## Milestones

1. **Graph and reference execution:** `Tensor` with `dispose()`, `using` support and `gw.memory()`; the dtype registry with `float32`, `int32` and `bool`; the IR, the op registry, and JS reference kernels for the ops the README example needs, plus an interpreter that runs a graph on `"js"`.
   Minimal op set: `reshape`, `transpose`, `matmul`, `add`, `sub`, `mul`, `div`, `sqrt`, `log`, `relu`, `greater`, `select`, `reduceSum`, `reduceMean`.
2. **Training:** autodiff; layers built through the op builder; losses, metrics and Adam as ops; `fit`, `evaluate`, `predict`. **Done when** the README example trains on `"js"`.
3. **Kernel registry and compiler:** kernel selection, lowering, memory plan, compile cache, `model.plan()`, conformance suite. The WebGPU backend ([GPU plan](desktop-gpu-acceleration.md#phase-1-webgpu-backend-in-the-browser), Phase 1) is built on this.
4. **Optimization hooks:** composite ops, rewrite rules, fallback policy; storage, compute and accumulation dtypes, conversions and master weights; the first narrow dtypes (`float16`, `bfloat16`, `int8`).
5. **Persistence:** save and load with op versions; export.
6. **Extension API:** add `ops.define`, `registerKernel`, `registerRewrite` and `dtypes.define` to `index.d.ts`, document them, and version the backend interface.
7. **Precision optimization:** designed in its own plan; builds on milestone 4.

## Prior art

- **TensorFlow.js:** ops are defined once; kernels are registered per backend (`registerKernel`) and gradients per op (`registerGradient`).
- **ONNX:** versioned operator sets keep saved models loadable as operators change.
- **ONNX Runtime:** execution providers claim the subgraphs they can run; everything else falls back to the CPU.
- **PyTorch:** decompositions reduce composite operators to a small core set, which `torch.compile` backends target.

## Open questions

1. **Canonical layout:** NCHW (matches PyTorch, which simplifies export) or NHWC (TensorFlow.js's choice, often faster on GPUs)?
2. **Eager mode:** do we offer immediate ops (`gw.ops.add(a, b)` returning a tensor) for preprocessing and debugging? It could reuse the compiler by compiling and caching single-op graphs. If yes, it also needs a `tidy`-style scope helper for its temporary tensors.
3. **Dynamic shapes:** is a symbolic batch dimension enough, or will sequence models need more symbolic dimensions?
4. **Fallback default:** `"error"` everywhere, or automatic fallback to `"js"` during development?
5. **Autotuning:** on by default? Where is its cache stored (IndexedDB in browsers, a file in Node)?
6. **Op version granularity:** per-op versions only, or also one global op set number, as in ONNX?
7. **Type promotion with custom dtypes:** how does an op that mixes, say, `float4_e2m1` and `bfloat16` pick its result dtype? A rank per dtype, or a promotion table that plugins extend?
8. **Saving narrow-dtype models:** store the master weights, the narrow weights, or a choice of either?
