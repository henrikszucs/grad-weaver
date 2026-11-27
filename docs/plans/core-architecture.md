# Plan: Core architecture (operations, backends, hardware-specific optimization)

**Status:** Milestone 1 implemented; milestones 2 and later are proposed
**Date:** 2026-11-27
**Related:** [desktop-gpu-acceleration.md](desktop-gpu-acceleration.md). That plan's Phase 0 is designed in detail here; where the two differ, this plan takes precedence.

## Goal

Define how GradWeaver represents computation so that:

- a model is defined, trained, saved and exported once, independent of hardware;
- every backend (JS/CPU, WebGL, WebGPU, CUDA, ROCm, remote) runs the same models, for training as well as inference (inference-only backends are out of scope);
- hardware-specific optimizations can be added later, by us or by third parties, without changing models or user code;
- saved models keep working across library versions and devices.

**Out of scope for now:** data-dependent control flow (loops and branches whose count or shape depends on tensor values). Loops with a fixed count are unrolled when the graph is built, which covers recurrent layers over fixed-length sequences.

## Short answers

- **Do we need a separate model for every hardware?** No. A model is a hardware-neutral graph plus weights. Each resource gets its own compiled *executable*, built and cached automatically from the same model. See [Compilation pipeline](#compilation-pipeline).
- **How do we stay hardware-agnostic?** User code and saved models only refer to *ops* from a versioned op set. Hardware is chosen only through `resources`, at compile time. See [Graph IR](#graph-ir).
- **How does a hardware-specific optimization replace an existing op?** Either register a faster *kernel* for the same op (chosen by constraints and cost), or register a *rewrite rule* that replaces a group of ops with one fused op. Models do not change. See [Hardware-specific optimization](#hardware-specific-optimization).
- **What if a backend lacks an op?** The compiler breaks the op into simpler ops. If that is not possible, the fallback policy applies (an error by default), at compile time, never partway through training. See [When a backend lacks a kernel](#when-a-backend-lacks-a-kernel).
- **Who writes gradients for optimized kernels?** Nobody, per kernel. Gradients are defined once per op as more ops, so every kernel of that op gets them. See [Automatic differentiation](#automatic-differentiation).
- **How do we know an optimized kernel is correct?** Every kernel is tested against the JS reference kernel, and every fused op against the simpler ops it replaces, by one shared conformance suite. See [Testing](#testing).
- **Are results identical on every device?** Starting weights are. Training results agree within tolerances, not bit for bit. See [Numerics and determinism](#numerics-and-determinism).
- **Can one model train on mixed hardware?** Yes, with data parallelism: the same graph is compiled for each resource, and one primary resource applies the weight updates. See [Multiple resources](#multiple-resources).
- **Where do weights live?** In *variables* that layers declare and the model owns. See [Variables and state](#variables-and-state).
- **How do saved models stay compatible?** They store the graph with op names and versions, plus weights in a canonical layout, and never anything backend-specific. See [Compatibility](#compatibility).
- **Must every backend support training?** Yes. Inference-only backends are out of scope.
- **How is memory freed?** You free only the tensors you create or receive, with `dispose()` or a `using` declaration; the library frees everything else. See [Memory and dispose](#memory-and-dispose).
- **Which data types are supported?** Any registered dtype, including 4-bit, 8-bit, block-scaled and arbitrary-precision formats. A separate precision optimizer suggests the narrowest dtypes that keep a model accurate. See [Data types](#data-types) and [Precision optimization](#precision-optimization).

## Terms

- **Op:** a hardware-neutral operation definition, such as `matmul` or `relu`: its inputs, attributes, output shape rule, gradient, and optionally how to express it with simpler ops. Ops say *what* is computed.
- **Kernel:** one backend's implementation of one op, such as a WGSL `matmul` for WebGPU. Kernels say *how*. One op can have several kernels, even on the same backend.
- **Backend:** one way of running computation, chosen by name with the `backend` option (`"js"`, `"webgpu"`, `"webgl"`, `"cuda"`, `"rocm"`, `"remote"`): device management, memory and kernels. `"remote"` is the backend for distributed computing.
- **Resource:** a configured device registered with `backend.addResource`, such as "the first CUDA GPU".
- **Graph:** the model as a network of op nodes; this is the IR (intermediate representation).
- **Variable:** a named tensor that persists between steps: a weight, an optimizer slot, or other layer state.
- **Executable:** a graph compiled for one resource: chosen kernels, memory plan and prepared weights.

## Overview

```
 User code                 layers, losses, metrics, optimizers (public API)
     |  layers describe themselves with ops
     v
 Graph IR                  hardware-neutral; saved, exported, versioned
     |  compiled once per resource, then cached
     v
 Compiler (core)           rewrites -> autodiff -> lowering -> element-wise fusion
     |                     -> coverage check -> kernel selection -> layout/dtypes
     |                     -> memory plan
     |                     uses: op registry, kernel registry, backend capabilities
     v
 Executable per resource   runs on that resource's device
```

Everything above the compiler is identical for every device. Everything hardware-specific lives in kernels, rewrite rules and backend capabilities. These are registered with the library, never stored in models.

## Graph IR

- A graph is a list of nodes. Each node has an op name, op version, inputs, attributes, and output shapes and dtypes inferred from the op's shape rule.
- Layers do not execute anything. Every layer, built-in or custom, implements `call(inputs, ops, context)`, which emits ops through a symbolic builder. `inputs` is always an array with one entry per connected input. The return value is one symbolic tensor, or an array of them for a layer with several outputs.

  ```js
  class Swish extends gw.layers.Layer {
      call([x], ops) {
          return ops.mul(x, ops.sigmoid(x));
      }
  }
  ```

  `Dense` is `matmul` + `add` + activation; `Flatten` is `reshape`. Because layers are made only of ops, every layer runs on every backend that supports those ops, including custom layers nobody wrote kernels for.
- **Training and inference:** the model builds two graphs, one for training and one for inference, and calls `call` once for each. `context.training` is a plain boolean, so a layer such as dropout branches with an ordinary `if`. Because `call` runs more than once (per graph, and per `share()` node), it must only emit ops and must not store anything on the layer.
- Losses, metrics and optimizer update rules are expressed in ops too. On a single resource, a whole training step (forward, loss, backward, weight update) is therefore one graph that runs on the device. With several resources the weight update is split off; see [Multiple resources](#multiple-resources).
- **Shapes:** the batch dimension is symbolic, written as the marker `gw.ops.BATCH`; all other dimensions are static. Shape rules may copy the marker but not calculate with it. An op that needs the batch size as a value reads it at run time with `ops.dim(x, 0)`. Planning uses the symbolic batch; kernels are created once the real batch size is known (see [Compilation pipeline](#compilation-pipeline)).
- **Broadcasting:** element-wise ops with two inputs follow NumPy's broadcasting rules. The builder records the resulting shape on the node, and autodiff sums gradients over the broadcast axes.
- **Layout:** each op fixes the logical layout of its inputs (see [open question 1](#open-questions)). Backends may use other physical layouts internally.
- **Dtypes:** every tensor in the graph has a dtype; see [Data types](#data-types).

## Wiring layers

`a.connect(b)` makes `b`'s output the input of `a`. A layer is one node in the graph, so:

```js
merged.connect(left, right);           // several inputs, in this order
head.connect(splitter.output(1));      // the second output of a layer with several outputs
const twin = dense.share();            // a new node that uses the same variables as dense
twin.connect(other);
```

- Calling `connect` twice on the same layer is an error. To use the same weights in two places, use `share()`.
- `model.create()` rejects cycles and layers that cannot be reached from `inputs`.
- Every layer has a `name`. It can be passed as an option; otherwise it is generated from the class name and a counter (`dense_1`, `dense_2`), in creation order. Saved weights are matched to layers by name.
- **Inputs:** `gw.layers.Input({ "shape", "dtype"? })` marks a model input. As a shortcut, any layer that is given a `shape` option and no connection gets an `Input` in front of it; this is what `Flatten({ "shape": [128] })` does in the README. `shape` never includes the batch dimension.
- **Activations:** a name such as `"relu"` is looked up in an activation registry (`gw.activations.define(name, (x, ops) => ...)`). A function with the same signature can be passed directly.

## Variables and state

Layers in the example above are stateless. Weights and other state live in *variables*, which a layer declares in `build` and reads in `call`:

```js
class Dense extends gw.layers.Layer {
    build([inputShape]) {
        const features = inputShape[inputShape.length - 1];
        this.kernel = this.addVariable("kernel", [features, this.units], {
            "initializer": this.kernelInitializer
        });
        this.bias = this.addVariable("bias", [this.units], {
            "initializer": new gw.initializers.Zeros()
        });
    }
    call([x], ops) {
        return ops.add(ops.matmul(x, ops.read(this.kernel)), ops.read(this.bias));
    }
}
```

- `model.create()` calls `build(inputShapes)` once per layer, when the input shapes are known. Layers made with `share()` reuse the variables and skip `build`.
- A variable has a name (`<layer name>/<variable name>`), a shape, a dtype, an initializer and a `trainable` flag (default `true`). The model owns all variables.
- In the graph, `ops.read(variable)` gives the current value and `ops.assign(variable, value)` sets a new one. Every read in a step sees the value from the start of the step; assignments take effect together when the step ends. A variable may be assigned once per step. This rule does not cost a second copy of every weight: the compiler orders the step so that the assignment comes after the last read, and then updates the buffer in place.
- A layer option `"trainable": false` freezes all of its variables: autodiff skips them and the optimizer does not update them. This is how a pretrained part of a model is kept fixed during fine-tuning.
- Autodiff computes gradients for the trainable variables. The optimizer keeps its own state (Adam's moments, the step counter) as variables too, and its update rule ends in `assign` nodes.
- State that is not trained, such as BatchNorm's running mean, is a variable with `"trainable": false` that the layer assigns itself in the training graph.

## Inputs and data

- **Samples and batches:** a `Dataset` loader returns one sample, without a batch dimension. The dataset stacks `batch` samples into one tensor with a leading batch dimension. `predict` takes tensors that already have the batch dimension, as in the README (`[1, 128]`).
- **Several inputs or outputs:** `x` and `y` are each a tensor, or an array of tensors in the order of the model's `inputs` and `outputs`. `predict` accepts and returns the same form.
- **Last batch:** the last batch of an epoch may be smaller. `"dropRemainder": true` skips it.
- **`split(ratio)`** moves a random share of the definitions added so far into a new dataset and returns it. The choice follows `seed`. The new dataset has the same loader and options. Later `add` calls change only the dataset they are called on.
- **`shuffle`** reorders the definitions before every epoch, from `seed` and the epoch number, so runs are repeatable.
- **`cacheMemory`** is the most host memory, in bytes, that loaded samples may occupy. Samples beyond it are loaded again when needed.
- **Loading:** up to `concurrency` loader calls run at once (a new option). If a loader rejects, `fit` rejects with an error that includes the data definition.

## Losses and metrics

- `losses[i]` compares `outputs[i]` with `y[i]`, and `lossWeights[i]` weights it. The training loss is the weighted sum. `model.create()` checks that the three arrays have the same length.
- With one output, every metric applies to it. With several, a metric names its output: `new gw.metrics.PSNR({ "output": 1 })` (default `0`).
- Logs keep the order of the `losses` and `metrics` arrays.
- **Loss terms from layers:** a layer can add a term to the training loss with `context.addLoss(value)` in `call`, for example a weight regularizer. These terms are added to the weighted sum. `ops.stopGradient(x)` blocks the gradient where a layer needs that.
- **Gradient clipping** is an optimizer option (`clipNorm`), applied to the averaged gradients before the update.
- **Aggregation over an epoch:** a reported loss is the mean over all samples, not the mean of batch means, so a smaller last batch does not distort it. A metric has two parts, both written in ops: `update` adds a batch to accumulator variables, and `result` computes the value from them. Accumulators are reset at the start of every epoch.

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
    "attrs": {},                                        // name -> { type, default }; this op has none
    "shape": ([x, kernel]) => [x[0], kernel[1]],        // output shape from input shapes
    "dtype": ([x]) => x,                                // output dtype; default: promotion of all inputs
    // How to express this op with simpler ops: used for fallback, testing and gradients.
    "decompose": (ops, [x, kernel, bias]) => ops.relu(ops.add(ops.matmul(x, kernel), bias))
    // Optional "grad": (ops, inputs, outputs, outputGrads) => inputGrads.
    // Without it, the gradient of the decomposition is used.
});
```

Rules:

- **Attributes** are declared with a type and a default, so they can be validated, saved and hashed. `shape`, `dtype`, `decompose` and `grad` receive them as a last argument.
- **Several outputs:** an op lists them in `"outputs"`, and `shape` and `dtype` return one entry per output.
- **Gradients see only inputs and outputs.** A `grad` function may not use values from inside the op. That is what lets a fused kernel skip the intermediate results.
- **Primitive ops** (`matmul`, `add`, `exp`, `reduceSum`, `reshape`, ...) have no decomposition and must have a JS reference kernel.
- **Composite ops** (`denseRelu`, `softmax`, `attention`, ...) must have a decomposition. They exist so that backends can implement a common group of ops as one faster kernel.
- `"js"` is the default backend as well as the reference: it is what runs when no other resource is added. A faster CPU backend (WebAssembly) can be added later as a separate backend.
- Every op must run on the `"js"` backend, through its reference kernel or its decomposition. That guarantees every graph runs somewhere and gives the tests a reference.
- Changing what an op computes means adding a new version; old versions stay loadable (see [Compatibility](#compatibility)).

## Kernel registry

Backends and plugins register kernels:

```js
gw.backend.registerKernel({
    "op": "matmul",
    "backend": "webgpu",
    "name": "webgpu.matmul.subgroupTiled",
    "version": 1,                                                     // raise when the kernel changes
    "dtypes": ["float16", "float32"],
    "requires": ["subgroups"],                                        // device features
    "supports": (node, device) => node.inputs[0].shape[1] % 8 === 0,  // shape/attribute limits
    "cost": (node, device) => { /* estimated seconds per call; lower wins */ },
    "create": (node, device) => { /* compile the shader, return { run(inputs, outputs) } */ }
});
```

For each node, kernel selection keeps the kernels that match the target backend, dtypes, device features and `supports`, then picks the lowest `cost`. Ties are broken by kernel name, so selection does not depend on the order in which packages were imported.

- **General kernels:** a kernel without `supports` accepts every shape and attribute. Each op that a backend offers needs at least one general kernel per dtype. The compile-time coverage check counts only general kernels, so it can run before the batch size is known and still guarantee that every node will find a kernel.
- **Cost** is an estimate in seconds. Estimates from different authors are only roughly comparable; measured times from autotuning replace them when available.
- **Batch size:** a kernel receives the batch size as a run-time argument and is created once for all batch sizes. A kernel that is faster with a fixed batch size sets `"fixedBatch": true` and is then created once per batch size. A smaller last batch therefore does not recompile the model.
- **`run` only queues work.** The device submits everything queued in a step at once (see [Backend interface](#backend-interface)).

Users can override the choice for debugging and inspect the result:

```js
const model = await gw.model.create({
    /* ...existing options... */
    "compile": { "kernels": { "matmul": "webgpu.matmul.naive" } }
});
const plan = model.plan("gpu0");
console.table(plan.nodes);          // node -> layer, chosen kernel, dtype, layout
console.log(plan.peakMemory);       // planned peak device memory, in bytes
```

Later, autotuning can replace estimated cost with measured time, cached per device and shape.

### Backends that take whole subgraphs

Some backends take a whole subgraph instead of single kernels. The main case is the `"remote"` backend, which claims the entire graph and sends it to its peer; a third-party backend that wraps an existing engine is another. Such a backend implements `claim(graph, device)`, which returns the subgraphs it can run as one unit. The compiler hands those to the backend and selects kernels for everything else. ONNX Runtime's execution providers work the same way. This replaces the `compile(graph)` / `run(op)` sketch that the GPU plan used to contain.

## Backend interface

Every backend is a module with the same internal interface. This is the authoritative version; the [GPU plan](desktop-gpu-acceleration.md#backend-module-interface-internal) refers to it.

```js
// src/backend/<name>/index.js
export default {
    "name": "webgpu",
    "interfaceVersion": 1,
    async isAvailable() { /* true if this runtime can use the backend */ },
    async createDevice(options) { /* resolves to a Device */ }
};

// Device:
//   features                    names that kernels list in "requires"
//   allocate(byteLength) -> buffer
//   write(buffer, bytes)        bytes: the tensor's host representation
//   read(buffer) -> Promise<bytes>
//   free(buffer)
//   submit() -> Promise         send all work queued by kernel run() calls
//   claim?(graph) -> subgraphs  only for backends that take whole subgraphs
//   onLost(callback)            the device disappeared (driver reset, GPU unplugged)
//   destroy()
```

- **Choosing a backend:** `addResource({ "backend": name })` selects the module by name. `"backend": "auto"` asks each local backend's `isAvailable()` in order of speed and takes the first that answers yes: `"cuda"` or `"rocm"` if their packages are installed, then `"webgpu"`, `"webgl"`, `"js"`. It never picks `"remote"`. `listResources()` shows which backend was picked.
- **Bytes, not floats:** buffers hold raw bytes. The dtype registry gives them meaning, so the interface does not change when dtypes are added.
- **One submission per step:** a kernel's `run(inputs, outputs)` is synchronous and only queues work (for WebGPU, commands in a shared encoder). The executable calls `submit()` once per step. Only `read` and `submit` wait for the device.
- **Transfers between devices** go through host memory at first: `read` on one device, `write` on the other. Direct transfers can be added later for pairs that support them.
- **Kernel generator:** GPU backends get most of their kernels from a generator in the core (`src/core/kernelgen/`), and hand-tune only the heavy ops. See [Generated and hand-tuned kernels](#generated-and-hand-tuned-kernels).

### Failures

- **Out of memory:** a failed allocation rejects the running `fit`, `evaluate` or `predict` with an `OutOfMemoryError` that names the resource and the bytes requested. `model.plan()` reports the planned peak memory, so the limit can be checked before training.
- **Device lost:** running calls reject with a `ResourceLostError`. Variables that existed only on that device are gone. Recovery is from the last checkpoint (see [Saving, loading and export](#saving-loading-and-export)); with several resources, the primary still holds the weights (see [Multiple resources](#multiple-resources)).

### Calls and concurrency

- **One call at a time per model:** `fit`, `evaluate`, `predict` and `export` on the same model run in the order they were called. A `predict` issued during `fit` (for example from `onEpochEnd`) runs between two training steps and sees the weights of the last finished step.
- **Several models on one resource** share the device. Their steps are interleaved; each model has its own memory plan, so their combined peak memory is the sum.
- **Not blocking the page:** `"js"` computes on the thread that called it. `fit` gives control back to the event loop between steps, so timers and rendering still run, but a long step still blocks. To keep a page responsive, run GradWeaver in a worker and reach it as a [remote peer](#remote-peers) over `postMessage`; no separate mechanism is needed.

## Compilation pipeline

Compilation is split into a cheap planning part and an expensive preparation part:

- **Planning** (steps 1–7) runs in `model.create()` for every resource in `resources`, with the batch dimension still symbolic. A missing kernel or unsupported dtype fails there, with a clear message.
- **Preparation** (steps 8–12) runs on first use of each graph, when the batch size is known: the training graph on the first `fit`, the inference graph on the first `predict` or `evaluate`.
- Results are cached. The cache key includes the graph hash, op versions, backend, device identity, precision policy, and the name and version of every registered kernel and rewrite; changing any of them recompiles.

Steps:

1. **Build the forward graph:** layers, losses and metrics. Apply the precision plan here: it sets the dtype of each tensor and adds the rounding nodes for narrow dtypes. It has to come before rewriting (which kernels exist depends on the dtype) and before autodiff (gradients must pass through the rounding nodes).
2. **Simplify:** fold constants, remove unused nodes, merge duplicate nodes, and apply algebraic identities (`x * 1`, `x + 0`, a transpose of a transpose, a reshape of a reshape). The identities are built-in rewrite rules that apply on every backend.
3. **Rewrite:** apply registered rewrite rules, e.g. `matmul` + `add` + `relu` → `denseRelu`, but only where the target resource has a kernel for the replacement.
4. **Differentiate** (training graph only): run [autodiff](#automatic-differentiation) on the rewritten graph, then add the optimizer updates. Because rewriting comes first, a fused op's own `grad` is used. Steps 2 and 3 then run again on the new nodes.
5. **Lower:** replace every composite op that has no kernel on the target with its decomposition, repeatedly, until each node has a kernel or is primitive.
6. **Fuse element-wise chains:** on backends with a kernel generator, group connected element-wise ops into single fused nodes (see [Generated and hand-tuned kernels](#generated-and-hand-tuned-kernels)). This runs after autodiff, so it also fuses the backward pass and the optimizer update.
7. **Check coverage:** every node must have a general kernel on the target, in its own dtype or in a wider one the [conversion rules](#data-types) allow, or belong to a subgraph a backend can `claim`. If not, the [fallback policy](#when-a-backend-lacks-a-kernel) applies.
8. **Select kernels** with the real shapes (see [Kernel registry](#kernel-registry)), or let subgraph backends `claim` their part. A kernel that needs another layout or dtype than its neighbours is charged the cost of the conversions. Selection starts as one pass in graph order; a search over whole graphs can come later.
9. **Layout and dtypes:** insert the layout and dtype conversions the chosen kernels need (e.g. float4 weights converted to float16), and remove redundant ones.
10. **Plan memory:** compute how long each tensor lives and reuse buffers; update in place only where the kernel declares it safe.
11. **Create kernels:** compile shaders or generate native code. This is the slow step, and its results are cached per device.
12. **Prepare weights:** upload them and, if a kernel asks, repack them into its preferred layout. The canonical copy is what gets saved and exported.

## Hardware-specific optimization

This is how somebody with a faster implementation for particular hardware adds it, without touching any model:

| The optimization covers | Mechanism | Example |
|---|---|---|
| One existing op, faster on some devices | Register another kernel for the op, with `requires`/`supports` limits and a lower `cost` | Tensor-core `matmul` for float16 on CUDA |
| Several ops that run faster as one kernel | Define a composite op with a decomposition, register a kernel for it, and register a rewrite rule that finds the pattern | `matmul` + `add` + `relu` → `denseRelu`; attention → flash attention |
| A different memory layout | The kernel declares its preferred layout; the compiler inserts conversions and repacks weights once (step 12) | NHWC convolutions on GPUs that prefer them |
| A whole-graph engine | The backend implements `claim` | the `"remote"` backend; a third-party backend wrapping another engine |
| Any chain of element-wise ops | Nothing to register: the compiler fuses the chain and the kernel generator writes its kernel | `mul` → `add` → `relu` in one pass over memory |

Rewrite rules are registered like kernels:

```js
gw.compiler.registerRewrite({
    "name": "fuse-dense-relu",
    "version": 1,
    "replacement": "denseRelu",
    // Return { nodes, inputs, attrs } if `node` ends the pattern, otherwise null.
    "match": (node, graph) => null
});
```

- **No lost values:** `nodes` lists the nodes the rule replaces. The compiler refuses the match if a result inside the pattern is used outside it, so rule authors cannot remove a value that something else needs.
- **Order:** rules are tried by `priority` (optional, higher first), then by name, until none matches. A replacement always has fewer nodes than its pattern, so rewriting ends.
- **Gradients:** rewriting runs before autodiff (pipeline step 3), and again on the backward graph afterwards.

Consequences:

- Installing an optimization package (say `@vendor/gradweaver-nvidia-kernels`) changes speed only. Results stay within tolerance, and saved models are unaffected.
- A model trained on one device loads on any other; the new device compiles its own executable.
- A composite op is a contract: any kernel for it must match its decomposition, which the conformance suite checks.

## Generated and hand-tuned kernels

GPU backends get their kernels in two ways (decided on 2026-11-27):

- **Hand-tuned, per backend, for the heavy ops:** `matmul`, convolution, and later attention. These dominate training time and have real room for tuning (tiling, shared memory, tensor cores), so each backend writes its own. A hand-tuned kernel is a template in the backend's own language that is filled in with the node's shapes and dtypes.
- **Generated, for everything else:** element-wise ops, reductions, casts, `select`, broadcasts and similar. These are limited by memory traffic, not arithmetic, so a hand-written version would be the same code. Each is described once in the kernel IR ("for each output element, compute this from these inputs"), and one emitter per backend turns it into WGSL, GLSL, PTX or HIP C++.

Both kinds are ordinary entries in the kernel registry. A backend can always register a hand-tuned kernel for an op that also has a generated one; the lower cost wins.

**Element-wise fusion** is what the generator makes possible, and usually the largest single gain on a GPU. A chain such as `mul` → `add` → `relu` → `mul` normally reads and writes the whole tensor four times. Fused, it reads the inputs once and writes once, with no buffers in between. The possible chains are unlimited, so they cannot be written by hand in advance; the generator writes the kernel for the chains a model actually contains. Adam's update, most losses and most of a backward pass are such chains.

How fusion works (pipeline step 6):

- The compiler groups connected element-wise ops, including broadcasts and casts between them, into one *fused node* that holds its ops as a small subgraph.
- A value that is also needed outside the group (for example, by the backward pass) becomes an extra output of the fused node. Nothing is computed twice and nothing is lost.
- A group can end in a reduction (`reduceSum` of an element-wise expression), which covers most losses.
- Each backend states its limits, such as the most inputs and outputs one kernel can have (WebGL is the strictest). Groups are split to fit.
- Fused nodes exist only in the compiled graph. Saved models, export and remote peers never see them.
- The `"js"` backend does not fuse. It stays the plain reference, and the conformance suite compares every fused kernel with the unfused chain on `"js"`.

Rewrite rules remain the way to fuse *named* patterns that have a hand-tuned kernel, such as `matmul` + `add` + `relu` → `denseRelu`. They run first (step 3), so the heavy ops are taken before element-wise fusion groups what is left.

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

1. Lower the op into simpler ops (pipeline step 5).
2. If that is not enough, apply the fallback policy, set per model in `compile.fallback`:
   - `"error"` (default): fail with a message naming the missing ops and the backend.
   - `"resource:<id>"`: run the unsupported subgraphs on another resource, usually `"js"`, with explicit transfers between devices. Slow, so only on request.

## Automatic differentiation

- Autodiff works on the graph, not on kernels. Each op defines its gradient as a function that emits more ops. The backward graph then goes through the same rewrites and kernel selection as the forward graph.
- Autodiff runs after the forward graph has been rewritten. A fused op that a rewrite rule put into the graph is therefore differentiated as one op, with its own `grad` if it has one.
- A composite op without a custom `grad` gets the gradient of its decomposition. An optimized composite op may still provide a custom `grad`, often another composite op (e.g. `flashAttentionBackward`), for speed.
- Kernel authors therefore never write gradients, unless they choose to optimize the backward op as well.

## Numerics and determinism

- **Initializers** run on the CPU with a seeded, counter-based random generator (such as Philox) and upload the result, so starting weights are identical on every device.
- **Training randomness** (dropout, shuffling) uses the same counter-based generator, implemented identically by every backend, so it matches across devices for the same seed.
- **Results** are not bit-identical across devices, because summation order and float16 rounding differ. The conformance suite defines tolerances per op and dtype. A deterministic mode (fixed summation order) can come later.
- **Precision:** the compiler may compute in a wider dtype than requested (e.g. float32 when a device lacks float16), with a warning, but never in a narrower one. See [Data types](#data-types).

## Multiple resources

By default, `resources: ["gpu0", "gpu1"]` means data parallelism. With more than one resource, the training step is split into two graphs:

- the **gradient graph** (forward, loss, backward), compiled for every resource;
- the **update graph** (the optimizer), compiled only for the *primary* resource, which is the first one in `resources`.

One step:

1. The batch is divided into equal shares, one per resource. Samples left over go to the first resources.
2. Every resource runs the gradient graph on its share.
3. The gradients are sent to the primary in canonical dtype and layout. The primary averages them, weighted by the number of samples in each share.
4. The primary runs the update graph. It holds the master weights and all optimizer state.
5. The primary sends the new weights to the other resources.

Rules:

- **No drift:** only the primary updates weights. The others receive them, so all resources hold identical weights even though their arithmetic is not bit-identical.
- **Other state:** metric accumulators are summed on the primary. Untrained layer state (such as BatchNorm statistics) is averaged the same way as gradients.
- **`evaluate` and `predict`:** `evaluate` divides each batch the same way and sums the accumulators on the primary. `predict` runs on the primary only.
- **Pace:** a step waits for every resource, so the slowest one sets the speed. Shares in proportion to device speed can come later.
- **Failure:** if a resource fails, `fit` rejects with a `ResourceLostError` that names it. The primary still holds the weights from the last finished step, so training can continue after the resource is removed. If the primary fails, recovery is from the last checkpoint.
- **Cost:** weights travel to every resource once per step. That is cheap between local devices and expensive over a network. Sending compressed updates, or synchronizing only every few steps, can be added later for [remote peers](#remote-peers).

Because every executable comes from the same graph, the resources can use different backends, such as a laptop's WebGPU and a desktop's CUDA through a remote peer.

### Remote peers

A remote resource is a resource of **another GradWeaver instance**, reached over the network. No other kind of server is supported, which keeps compatibility checks simple. The library does no networking itself: the application opens the connection and hands GradWeaver a channel (see the [GPU plan](desktop-gpu-acceleration.md#phase-4-remote-resource-with-distributed-training)). The rules that concern the core are:

- **Handshake:** when they connect, the two instances exchange their library version, wire protocol version, ops (name and version), dtypes (name and definition version) and the features of the offered devices.
- **What must match:** the wire protocol version, and every op and dtype the model's graph uses. `model.create()` checks this and fails with a list of what the peer lacks. Library versions may differ.
- **What may differ:** kernels, rewrite rules and backends. The peer receives the hardware-neutral graph, in the same serialized form as a saved model, and compiles it for its own device.
- **No code crosses the network.** Custom ops and dtypes travel by name and version, so a plugin that defines them must be installed on both sides. Custom layers need nothing on the peer, because a layer is only ops by the time it is sent.
- **Data:** the instance that runs `fit` loads the batches and sends each peer its share.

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
- **Layer structure is kept:** every node records the name and class of the layer that emitted it. Export can then group ops into modules, and `model.plan()` can show layers.
- **Dtypes in saved models:** each dtype is recorded by name and definition version. Standard float and integer formats are fully described by their parameters, so they load anywhere; dtypes with a custom codec need their plugin installed.
- **Export** (e.g. to PyTorch) maps each op to the target's operator. A composite op without a mapping is exported through its decomposition.
- **Backend and plugin packages** declare which version of the internal backend interface they implement. The core refuses to load an incompatible version and says why.
- **Public vs internal:** layers, model, data, `ops.define`, `registerKernel` and `registerRewrite` are public API and follow semantic versioning from 1.0. Everything under `src/core/` is internal.

## Saving, loading and export

```js
// Save: chunks are Uint8Arrays, delivered in order. `name` is the file a chunk belongs to.
await myModel.export((chunk, name) => file.write(chunk));

// Load: from a Uint8Array, a ReadableStream or an async iterable of chunks.
const loaded = await gw.model.load(source, { "resources": ["cpu"] });
```

- **Native format** (the default for `export`): one stream with a JSON header (format version, graphs, op versions, dtype definitions, variable names, shapes and byte offsets) followed by the variables as raw little-endian bytes. Streaming keeps large models out of memory.
- **Which graphs are saved:** the forward graph in both its training and inference form (they differ where layers such as dropout do), the loss and metric graphs, and the optimizer's update rule. Nodes that the forms share are stored once. The backward graph is not saved; it is derived again when the model is loaded. That is what lets a loaded model run `fit`. `load` accepts `losses`, `metrics` and `optimizer` options to replace the saved ones.
- **Loading is safe:** a file contains only data. Loading never runs code from it, and the header is validated (known ops, shapes that match the byte lengths) before anything is allocated.
- **Weights only:** `model.loadWeights(source)` copies variables from a saved file into a model built in code, matching them by variable name. `{ "strict": false }` skips names that are missing on either side. Together with `"trainable": false` on layers, this is the fine-tuning path: build the new model, load the pretrained weights into the layers that match, freeze them.
- **Checkpoints:** `export(callback, { "optimizer": true })` also writes the optimizer state, step counter and random-generator counters. Loading such a file resumes training where it stopped. To checkpoint during training, call `export` from `onEpochEnd`; `fit` waits for a callback that returns a Promise, so no separate checkpoint option is needed.
- **Loaded models** can run `fit`, `evaluate`, `predict` and `export`. They cannot be re-wired with `connect`, because the file holds a graph, not layer objects. A model that uses custom ops or custom-codec dtypes needs their plugins installed; a model that only uses custom *layers* needs nothing.
- **PyTorch:** `export(callback, { "format": "pytorch" })` writes two files: a generated Python file that defines an `nn.Module`, with one submodule per layer, and the weights as a safetensors file. The callback's second argument names the file each chunk belongs to (`model.py`, `model.safetensors`; the native format writes a single `model.gw`). Ops without a PyTorch operator are exported through their decomposition.

## Testing

- **Conformance suite**, exported so plugin authors can run it on their kernels:
  - every kernel on every available backend vs. the JS reference, with randomized shapes, within tolerance;
  - every composite-op kernel vs. its decomposition;
  - generated fused kernels vs. the unfused chain, for randomly built chains;
  - every gradient vs. numerical finite differences.
- **Model tests:** the README example trains on every available backend, and the loss after N steps agrees across backends within tolerance.
- **Leak checks:** no device allocations remain after each test.

## Public API changes

The user-facing API below is declared in `src/index.d.ts`, which is the spec; `examples/` shows it in use. The extension API (`ops.define`, `registerKernel`, `registerRewrite`, `dtypes.define`) and the precision API are not declared yet; they are added in milestones 6 and 9.

Conventions that hold across the whole API:

- Every class is created with `new` and takes one options object.
- Anything that touches a device returns a Promise.
- Options have defaults wherever a sensible one exists. A model needs only `inputs`, `outputs`, `losses` and `optimizer`; without `resources` it runs on a `"js"` resource that is added automatically.
- Layers, losses, metrics and activations are all written with the same op builder, so custom ones run on every backend.
- Tensors and models hold device memory and are freed with `dispose()` or `using`.

Additions compared with the first draft of the declarations, including those from the [GPU plan](desktop-gpu-acceleration.md#phase-0-core-prerequisites) (`Tensor.data()`, `Tensor.dispose()`, extended `ResourceOptions`, `backend.removeResource`):

- The `addResource` option that selects the backend is named `backend` (it was `protocol`), and accepts `"auto"`.
- `backend.addResource` resolves to the resource id; `backend.isAvailable(name)`, `backend.listResources()`, `backend.offerResources(channel, options)`, `backend.createChannel(socket)`.
- `connect` returns the layer, so layers can be chained.
- `context.addLoss(value)`, `ops.stopGradient(x)`, and the optimizer option `clipNorm`.
- `fit` resolves to the logs of every epoch.
- A `gw.errors` namespace.

- `Layer.call(inputs, ops, context)` and `Layer.build(inputShapes)`, implemented by layers, including custom ones; `Layer.addVariable(name, shape, options)`.
- Wiring: `connect(...sources)` with several inputs, `layer.output(index)`, `layer.share()`, a `name` option on every layer, and `gw.layers.Input`.
- `gw.activations.define(name, fn)`; `activation` also accepts a function.
- `gw.initializers.Zeros` (needed for biases).
- Several inputs and outputs: `x`, `y` and the argument and result of `predict` may be arrays of tensors. An `output` option on metrics.
- `Dataset` options `dropRemainder` and `concurrency`.
- `fit` options: `signal` (an `AbortSignal` that stops training after the current step) and `callbacks.onBatchEnd`. An optimizer's `learningRate` may be a function of the step number; it is evaluated on the host and passed into the step graph.
- `gw.model.load(source, options)`, `model.loadWeights(source, options)`, and an options argument for `model.export` (`format`, `optimizer`).
- A `trainable` option on every layer.
- Errors: `OutOfMemoryError` and `ResourceLostError`.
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
    kernelgen/             kernel IR and element-wise fusion; emitters live in each backend
  ops/
    definitions/           op definitions
    reference/             JS reference kernels (used by the "js" backend)
  backend/
    registry.js            addResource, removeResource, registerKernel, backend loading
    js/  webgpu/  webgl/  remote/
  layers/  activations/  initializers/  losses/  metrics/  optimizers/  data/  model/
```

The existing empty folders `src/losses/`, `src/model/` and `src/ops/` fit this layout.

## Milestones

1. **Graph and reference execution (done):** `Tensor` with `dispose()`, `using` support and `gw.memory()`; the dtype registry with `float32`, `int32` and `bool`; the IR with variables, the op registry, and JS reference kernels for the ops the README example needs, plus an interpreter that runs a graph on `"js"`. Also the project basics: package entry points (`exports`, `types`), a `node:test` runner, and CI that runs lint and tests.
   Minimal op set: `constant`, `read`, `assign`, `dim`, `cast`, `reshape`, `transpose`, `broadcastTo`, `matmul`, `add`, `sub`, `mul`, `div`, `neg`, `abs`, `sqrt`, `exp`, `log`, `relu`, `greater`, `select`, `reduceSum`, `reduceMean`.
   (`broadcastTo` and `dim` are needed by the gradients of the reductions; `exp` and `log` by Adam's bias correction and by PSNR.)
   As built: there is also an `input` op for values fed into a graph. Variables start from an `initialValue` or zeros until initializers arrive in milestone 2. Op definitions have no `grad` or `decompose` yet; those come with autodiff (milestone 2) and composite ops (milestone 4). Tensors live in host memory only, so the `FinalizationRegistry` only keeps `gw.memory()` correct for now.
2. **Training:** autodiff; wiring (`connect`, `Input`, `share`); layers built through the op builder; losses, metrics and Adam as ops; `Dataset`; `fit`, `evaluate`, `predict`. **Done when** the README example trains on `"js"`.
3. **Kernel registry and compiler:** the backend interface, kernel selection, lowering, memory plan, graph serialization and hashing, compile cache, `model.plan()`, conformance suite; the kernel generator (kernel IR, element-wise fusion) with its first emitter, WGSL. The WebGPU backend ([GPU plan](desktop-gpu-acceleration.md#phase-1-webgpu-backend-in-the-browser), Phase 1) is built on this.
4. **Optimization hooks:** composite ops, rewrite rules, fallback policy; storage, compute and accumulation dtypes, conversions and master weights; the first narrow dtypes (`float16`, `bfloat16`, `int8`).
5. **Persistence:** `export` and `load` in the native format, with op versions; checkpoints; export to other formats.
6. **Extension API:** add `ops.define`, `registerKernel`, `registerRewrite` and `dtypes.define` to `index.d.ts`, document them, and version the backend interface.
7. **Op and layer catalog:** convolution, pooling, normalization, dropout (which needs a `random` op built on the counter-based generator), embedding (`gather`), `concat`, `softmax` and the layers built on them. Can run alongside milestones 3–6. Needed for the convolutional benchmark in the GPU plan.
8. **Several resources:** data parallelism across local resources, then remote peers ([GPU plan](desktop-gpu-acceleration.md#phase-4-remote-resource-with-distributed-training), Phase 4). Needs the graph serialization from milestone 3.
9. **Precision optimization:** designed in its own plan; builds on milestone 4.

## Prior art

- **TensorFlow.js:** ops are defined once; kernels are registered per backend (`registerKernel`) and gradients per op (`registerGradient`).
- **ONNX:** versioned operator sets keep saved models loadable as operators change.
- **ONNX Runtime:** execution providers claim the subgraphs they can run; everything else falls back to the CPU.
- **PyTorch:** decompositions reduce composite operators to a small core set, which `torch.compile` backends target.

## Open questions

1. **Canonical layout:** NCHW (matches PyTorch, which simplifies export) or NHWC (TensorFlow.js's choice, often faster on GPUs)?
2. **Eager mode:** do we offer immediate ops (`gw.ops.add(a, b)` returning a tensor) for preprocessing and debugging? It could reuse the compiler by compiling and caching single-op graphs. If yes, it also needs a `tidy`-style scope helper for its temporary tensors. Without it, custom layers still need a way to look at intermediate values, for example `predict(x, { "fetch": [layer] })`.
3. **Dynamic shapes:** is a symbolic batch dimension enough, or will sequence models need more symbolic dimensions? Until this is decided, shape rules cannot calculate with the batch dimension (so a `reshape` cannot merge it with another dimension).
4. **Fallback default:** `"error"` everywhere, or automatic fallback to `"js"` during development?
5. **Autotuning and caches:** is autotuning on by default? Where are its results and the compile cache stored between runs (IndexedDB in browsers, a file in Node), or do they live only in memory at first?
6. **Op version granularity:** per-op versions only, or also one global op set number, as in ONNX?
7. **Type promotion with custom dtypes:** how does an op that mixes, say, `float4_e2m1` and `bfloat16` pick its result dtype? A rank per dtype, or a promotion table that plugins extend?
8. **Saving narrow-dtype models:** store the master weights, the narrow weights, or a choice of either?
9. **Precision defaults:** `compile.precision` sets a model's default float dtype, and a precision plan overrides it per tensor. Should a resource be able to cap precision too, or only report what it supports? This plan assumes it only reports.
10. **Per-sample weights:** should a loader be able to return a `weight` next to `x` and `y`, so that some samples count more in the loss?