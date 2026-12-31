# Plan: Core architecture (operations, backends, hardware-specific optimization)

**Status:** every milestone is implemented; what each leaves open is named here and listed with it. Milestones 1, 2 and 7 (with attention, for sequences) implemented, and the catalog grown in [the ops and layers plan](done/2026-12-07-ops-and-layers.md) (the element-wise ops, picking along an axis, argMax and the other reductions, dilated and grouped convolutions, the 1-D, 3-D, transposed, depthwise and separable convolution layers, pooling in 1-D to 3-D with strides and padding, resampling, cropping and padding, recurrent layers, attention variants and more); milestone 3 implemented for the `"js"` backend, the `"wasm"` backend ([its plan](done/2026-11-30-webassembly-backend.md)), the WebGPU backend (working, with a few parts open) and the WebGL backends (every dtype each holds; see [their plan](done/2026-12-01-webgl-backends.md)); milestone 4 implemented (its kernel dtype declarations on the CPU backends on 2026-12-08, step 2 of [the solid-backends plan](done/2026-12-08-solid-backends.md), which also implemented `compile.precision` and the upgrade of older op versions; on the GPU backends, with a fallback to a resource of any backend, in its step 5, the same day); milestone 5 implemented (the native format, and export to PyTorch); milestone 6 implemented (the extension API); milestone 8 implemented (data parallelism on local resources and on remote peers); milestone 9 implemented (precision plans: the narrowest float dtypes for a model's weights that keep its accuracy; see its own plan); Keras's other optimizers, learning-rate schedules, losses and initializers added in [the optimizers, losses and initializers plan](done/2026-12-08-optimizers-losses-initializers.md); other tools' files, both ways (ONNX, Keras, TensorFlow.js, PyTorch's files, NumPy), with `gw.model.import()`, `importWeights()` and `export()` in place of `load()` and `loadWeights()`, in [the model formats plan](done/2026-12-12-model-formats.md); ops on tensors outside a model (`gw.ops.eager`, `gw.ops.Computation`), [open question 2](#open-questions), in [the eager ops' plan](done/2026-12-28-eager-ops.md), and gradients in a Computation (`ops.gradients`) in [a plan of their own](done/2026-12-29-gradients-in-computations.md). See [Milestones](#milestones).
**Date:** 2026-11-27
**Related:** [2026-11-27-desktop-gpu-acceleration.md](2026-11-27-desktop-gpu-acceleration.md). That plan's Phase 0 is designed in detail here; where the two differ, this plan takes precedence.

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
- **Backend:** one way of running computation, chosen by name with the `backend` option (`"js"`, `"wasm"`, `"webgpu"`, `"webgl2"`, `"webgl"`, `"cuda"`, `"rocm"`, `"oneapi"`, `"directx"`, `"vulkan"`, `"metal"`, `"remote"`): device management, memory and kernels. `"remote"` is the backend for distributed computing. Which are implemented and which are planned is in the README's [Backends and platforms](../../README.md#backends).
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
- **Shapes:** the batch dimension is symbolic, written as the marker `gw.ops.BATCH`; all other dimensions are static. Shape rules may copy the marker but not calculate with it, except that `reshape` may merge it with the dimensions behind it, which gives a multiple of it (see [open question 3](#open-questions)). An op that needs the batch size as a value reads it at run time with `ops.dim(x, 0)`. Planning uses the symbolic batch; kernels are created once the real batch size is known (see [Compilation pipeline](#compilation-pipeline)).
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
- **Gradient clipping** is an optimizer option, applied to the averaged gradients before the update: `clipNorm` scales them down together when their global norm exceeds it, and `clipValue` (since 2026-12-08) clips each value first.
- **Aggregation over an epoch:** a reported loss is the mean over all samples, not the mean of batch means, so a smaller last batch does not distort it. A metric has two parts, both written in ops: `update` adds a batch to accumulator variables, and `result` computes the value from them. Accumulators are reset at the start of every epoch.
- **Built in** (as of 2026-11-28): the losses `MeanSquaredError`, `SoftmaxCrossEntropy` and `BinaryCrossEntropy`, and the metrics `PSNR`, `CategoricalAccuracy`, `BinaryAccuracy` and `MeanAbsoluteError`. The cross-entropies take scores, not probabilities: softmax or the sigmoid is part of the loss, so that it can be calculated without overflow (log-softmax with the largest score subtracted; relu(s) - s·y + log(1 + exp(-|s|))). The targets are one-hot or probabilities. Since 2026-11-29 a loss says what targets it takes (`targetOf(output)`, by default the output's own shape and dtype), and the model makes its targets so: `SparseSoftmaxCrossEntropy` and `SparseCategoricalAccuracy` take class numbers ([batch, ...] int32 for scores [batch, ..., classes]). They compare the numbers with the classes exactly, as integers (`greater` and `maximum`), rather than with a `gather` from a table of one-hot rows, which would hold classes × classes values. The metrics of an output must take its loss's targets, which the model checks. The class metrics sum each batch on the device, so that a GPU sends one number per batch to the float64 accumulators on the host. Since 2026-12-08 ([the optimizers, losses and initializers plan](done/2026-12-08-optimizers-losses-initializers.md)), Keras's other losses: for regression `MeanAbsoluteError`, `Huber`, `LogCosh`, `MeanSquaredLogarithmicError`, `MeanAbsolutePercentageError`, `CosineSimilarity` and `Poisson`; for classes `KLDivergence`, the focal cross-entropies (binary, softmax and sparse) and the hinges (`Hinge`, `SquaredHinge`, `CategoricalHinge`), and `labelSmoothing` on the three cross-entropies; for segmentation `Dice` and `Tversky`. Those that take the log or the exp of a probability or a rate take scores, or log rates for `Poisson`, and every loss gives one value per sample (Dice and Tversky over a sample's positions, not the batch's as Keras's default). The optimizers beside `Adam` and `AdamW`: `SGD`, `RMSprop`, `Adagrad`, `Adadelta`, `Adamax`, `Nadam` and `Lion`, with Keras 3's rules and defaults, and `amsgrad` on Adam; decoupled weight decay (`weightDecay`, `excludeFromWeightDecay`) on every optimizer; Keras's learning-rate schedules, saved with their optimizer in a model file. Since 2026-12-10 ([the training essentials plan](done/2026-12-10-training-essentials.md)), the metrics `Precision`, `Recall`, `F1`, `MeanIoU`, `AUC`, `TopKCategoricalAccuracy` and `SparseTopKCategoricalAccuracy`; and weights in the losses: of classes (`classWeights`, `positiveWeight`) and of samples (`sampleWeights`), divided by their sum or by the number of samples (`divideBy`).

## Data types

Data types are not a fixed list. Besides the standard formats, a model can use integers and floats of any size and codebooks of any values, so that any precision scenario can be expressed. A dtype is described by:

- **Storage:** bits per element.
- **Value format:** for floats, the exponent bits, mantissa bits, and whether infinity and NaN exist (this is what distinguishes FP8 E4M3 from E5M2); for integers, whether they are signed; for codebooks, the list of values.
- **Reference codec:** JavaScript code that converts numbers exactly to and from the stored bit patterns. The `"js"` backend and the tests use it.

Built-in dtypes, implemented:

- **Native:** every type JavaScript has a typed array for (`float16`, `float32`, `float64`, `int8`, `int16`, `int32`, `uint8`, `uint16`, `uint32`) and `bool`. 64-bit integers are left out: JavaScript holds them as BigInts, which kernels cannot mix with numbers.
- **Industry formats:** `fp4_e2m1` (FP4), `fp8_e4m3` and `fp8_e5m2` (FP8), `bfloat16`.
- **Any other size**, through the classes below. 64-bit integers stay out; the widest integer is 32 bits and the widest float is `float64`.

**Standard formats and classes** (decided on 2026-11-27). The standard formats are used by name. Every other size is described with a class in `gw.dtypes`, and the object is passed wherever a dtype is accepted:

```js
const int5 = new gw.dtypes.Integer({ "bits": 5 });                              // 1 to 32 bits; "signed": false for unsigned
const tiny = new gw.dtypes.Float({ "exponentBits": 3, "mantissaBits": 2 });      // up to 32 bits in total
const half = new gw.dtypes.Float({ "exponentBits": 5, "mantissaBits": 10, "infinity": true });
const ternary = new gw.dtypes.Codebook({ "levels": [-1, 0, 1] });                // any fixed set of values

const weights = new gw.data.Tensor(values, shape, { "dtype": tiny });
const quantized = ops.cast(x, int5);
```

- **`Integer`:** 8, 16 and 32 bits give the native integers; every other width is packed.
- **`Float`:** one sign bit, then exponent and mantissa, laid out as in IEEE 754 with subnormal numbers. `infinity` reserves the highest exponent for infinity and NaN. `nan` alone makes a single bit pattern NaN, which is the layout of FP8 E4M3 (at most 16 bits). With neither, every bit pattern is a number and the range doubles. Up to 10 exponent bits (11 with `infinity`). The layouts of `float16` and `float32` give those native types.
- **`Codebook`:** the dtype holds exactly the listed values.
- **Names.** Every such dtype has a name that states its whole layout: `int5`, `uint13`, `float6_e3m2`, `float16_e5m10_ieee`, `float8_e4m3_nan`. Graphs and saved models store the name, and the name can be used in place of the object, so a saved model loads anywhere without a plugin. A plain `float…_e…m…` name always means "no infinity, no NaN". The industry formats therefore have names of their own (`fp8_e4m3` is `float8_e4m3_nan`, `fp8_e5m2` is `float8_e5m2_ieee`). A codebook's name is made from its bit count and a fingerprint of its levels, unless one is given; its levels have to be stored with the model.

The purpose is to be able to express any scenario: a model can be stored and tested at any precision today, and a backend that has hardware support for some width can register a kernel for exactly that dtype later. Where it has none, the dtype is storage-only on that backend.

**Packed dtypes, as implemented** (`src/core/packed/`). A packed dtype has 1 to 32 bits per element and is described by a codec: which bit pattern is nearest to a number, and which value a bit pattern has. Integers and regular floats are calculated; irregular formats and codebooks are looked up in a table of all their values (up to 16 bits). The three classes above map onto these codecs.

From the table the library derives three functions: *quantize* (round numbers to the nearest value the dtype can hold), *encode* (numbers to packed bytes) and *decode*. The rules:

- **Rounding** is to the nearest value; a tie goes to the value with an even bit pattern, as in IEEE 754. Out-of-range numbers **saturate** at the largest value instead of becoming infinity or wrapping. NaN becomes zero in formats without a NaN.
- **Storage:** a tensor of a packed dtype is kept as packed bytes, element *i* at bit *i* × bits, lowest bits first. An FP4 tensor takes half a byte per element. `tensor.data()` returns the values as numbers; `tensor.bytes()` and `Tensor.fromBytes()` give and take the packed form. (This replaces the earlier idea that `data()` returns the packed bytes: values are what callers want, and `fromBytes` removes the ambiguity between a `Uint8Array` of values and one of codes.)
- **Computation:** kernels calculate with ordinary numbers (float32 for floats that fit it, float64 for wider ones; int32 or float64 for integers), and the interpreter quantizes every result of a packed dtype. So all ops work for all packed dtypes without a kernel of their own, and a tensor of a narrow dtype only ever holds representable values.
- **Quantizing** a tensor is `ops.cast(x, "fp8_e4m3")`.
- **Native integers wrap, packed integers saturate.** `int8`, `int16` and `int32` (and their unsigned forms) behave like JavaScript typed arrays and NumPy: `250 + 10` is `4` as `uint8`. Every other width saturates: `int7` stops at 63. This is deliberate: saturation is what quantization wants, and changing the native types would cost a clamp on every integer result.
- **Mixing:** two tensors of the same packed dtype give that dtype. A packed dtype mixed with any other first widens to float32 (or to the native integer that holds it). A plain number next to a packed tensor stays float32: `ops.mul(x, 0.01)` would otherwise round 0.01 to 0 in FP4.

Not implemented yet:

- **Scaled quantization:** formats where a scale (and zero point) accompanies the codes, per tensor or per block: affine int8, MXFP4, NF4 with per-block scaling. This is what integer hardware accelerates. See [Scaled quantization](#scaled-quantization) for the proposed design.
- **Training through quantization:** done. The straight-through estimator came with autodiff (milestone 2) and master weights later; see "Training with narrow dtypes" below.
- **Speed:** the reference backend computes narrow dtypes in float32, so they save memory in stored tensors but do not run faster. A dtype only runs faster where a backend has a kernel that calculates in it natively. Two ways to get there: hardware that supports the format (float16, bfloat16 and FP8 on recent GPUs), and packing several narrow integers into one machine word, so that one 64-bit operation works on eight 8-bit values at once. The second needs no special hardware, but each op needs care so that a carry does not spill from one value into the next; it suits a WebAssembly or native CPU backend (which also have real SIMD), not the JavaScript reference.
- **Choosing dtypes automatically** is the [precision optimizer](#precision-optimization).

**Promotion, as implemented:** different kinds give the later of bool, integer, float, at that type's own width (`int32` with `float32` is `float32`, as in PyTorch). The same kind gives the wider type. A signed with an unsigned integer gives the smallest signed integer that holds both (`uint8` with `int8` is `int16`), or `float64` when none exists (`uint32` with `int32`). Arithmetic on `bool` gives `int32`; division, `sqrt`, `exp`, `log` and `reduceMean` give a float (`float32` for integer inputs). Integer results that leave their range wrap.

**Host representation:** where JavaScript has a matching typed array (`Float32Array`, `Float64Array`, `Float16Array`, `Int8Array`, ...), tensors use it. Everything else (sub-byte formats, FP8, bfloat16, block-scaled formats, and formats wider than 64 bits) is packed into a `Uint8Array` and interpreted through the dtype. `tensor.data()` returns the host representation; `tensor.data("float32")` converts.

**Arbitrary precision:** a format such as a 256-bit float is a registered dtype whose codec and kernels do the arithmetic in software. It runs only where kernels exist for it, which will usually mean only `"js"`.

**Three dtypes per computation:**

- the *storage dtype*: how a tensor is kept in memory (e.g. weights in `float4_e2m1`);
- the *compute dtype*: what a kernel calculates in (e.g. `float16`);
- the *accumulation dtype*: what sums are kept in (e.g. `float32` inside a `matmul`).

Kernels declare which combinations they support (see [Kernel registry](#kernel-registry)). The compiler inserts conversions where needed (e.g. float4 weights converted to float16 before a `matmul`), so a device with no 4-bit kernel can still run a 4-bit model.

**Storage reduction versus faster operations.** A narrow dtype always makes stored tensors smaller. It makes an op faster only on a device that has a kernel calculating in that dtype. The compiler decides this per node and per device:

1. If a kernel accepts the node's dtype as it is stored, the op runs natively in it.
2. If not, the compiler inserts a conversion to a dtype some kernel accepts, and a conversion back. The dtype is then storage-only for that op on that device.
3. Where both are possible, the lower cost wins; a conversion is charged to the kernel that needs it.

The same model can therefore run natively on one GPU and through conversions on another, without any change to the model. `model.plan()` shows which of the two happened for each node.

**Conversion rules:**

- The compiler may convert to a wider dtype automatically: float4 storage to float16 compute, or float16 to float32 on a device without float16 support (with a warning).
- It never silently computes in a narrower dtype than the model asks for. If no kernel on the device can compute at the requested precision (for example float64 on WebGPU, which has no 64-bit floats), the [fallback policy](#when-a-backend-lacks-a-kernel) applies.

**As built on WebGPU** (`src/backend/webgpu/dtypes/`), the dtypes of a model fall into three groups on a device:

1. **Native:** the device calculates in them (float32, int32, uint32, bool).
2. **Widened (storage-only):** the device holds every value exactly in a wider type, calculates in f32, i32 or u32, and rounds each result back to the dtype by the host's own rules: wrapping for int8, int16, uint8 and uint16; round half to even with the format's saturation or overflow for float16, bfloat16, FP8, FP4 and the other packed floats that float32 holds; saturation for packed integers up to 30 bits; the nearest level for codebooks up to 256 levels. The conversion is inside each generated kernel rather than a node of its own. Such a dtype runs on the device without error and with the host's rounding, but not faster. It saves memory only where the wider type is narrower than 32 bits: with `shader-f16`, float16, FP8 and FP4 take 16 bits.
3. **Impossible:** no type of the device holds the values exactly (float64, wider packed formats), or the exact result can need more than 32 bits on the way (a `matmul` or `reduceSum` of saturating packed integers, which would wrap in i32). These run on the host (see milestone 3).

`model.diagnostics()` reports both: group 2 as `"dtype-widened"` warnings, group 3 as `"dtype-on-host"` or `"op-on-host"`. Those are warnings when a user's layer is involved, and infos when only the built-in losses, metrics and optimizer are, which keep their small sums in float64. On `"js"`, packed dtypes are reported as widened too: the CPU calculates them in float32 or float64.

**Is the emulation exact?** Holding a narrow value in a wider type is always exact. For a single `+`, `−`, `×`, `÷` or `√`, a correctly rounded result with p′ digits, rounded once more to p digits, is the correctly rounded p-digit result whenever p′ ≥ 2p + 2. A result can come out wrong only if the first rounding lands exactly on a tie of the narrow format, and with that many extra digits it cannot. float32 has p′ = 24: enough for FP8 (p = 3 or 4), FP4, bfloat16 (p = 8) and float16 (p = 11, exactly at the bound). The host qualifies, because it rounds a correctly rounded double to float32 and then to the format. WGSL rounds `+`, `−` and `×` correctly in float32, so for those the GPU's result is the narrow format's own, bit for bit. Three things are not covered:
- Operations that are not correctly rounded, which on a GPU are `÷` and `√` (a few units in the last place) and `exp` and `log`, can land on the other side of a tie, one step away.
- Sums of many terms (`matmul`, `reduceSum`) are calculated wide and rounded once at the end, as FP8 hardware does too. The order of additions differs between devices, so the wide sum, and rarely its rounding, can differ.
- A GPU may flush float32 subnormals to zero, so bfloat16's smallest values can become 0.

**Training with narrow dtypes:** a typical weight update is smaller than the gap between two neighbouring 4-bit values, so updating 4-bit weights directly would lose most updates. Training therefore keeps *master weights* and optimizer state in a wider dtype (`float32` by default), and uses the narrow dtype for the forward and backward computation. Gradients pass through the rounding step as if it were not there (the "straight-through estimator"). This is how quantization-aware training works.

**Master weights, as implemented** (2026-11-28):
- **Which variables:** a variable that a layer declares in a float narrower than float32 (float16, bfloat16, FP8, FP4, other packed floats, codebooks) and that is trained gets `masterDType` "float32", or "float64" for a packed float that float32 cannot hold. Frozen variables, integers and the wide floats keep their own dtype. A bare graph (`graph.addVariable`) gets masters only when asked for (`masterDType`).
- **Storage and reads:** the variable stores and the device keep the master. `ops.read()` rounds it to the variable's dtype with a `cast`, so a layer calculates with exactly the narrow values, and the cast's gradient passes straight through to the master. `graph.masterReads` switches the rounding off for code that works on the masters.
- **Updates:** the optimizer runs with master reads, so `ops.read(variable)` in `apply()` gives the master, and the update is assigned to the master in its own dtype. Adam's state was float32 for narrow variables already. An update far smaller than the gap between two fp8 values now adds up, and moves the fp8 weight once the master crosses the midpoint (a test trains an fp8 factor from 1 towards 1.2 with steps of 0.01, which without a master would never leave 1).
- **Starting values:** the initializer's values unrounded in the master, from the same random stream. The first forward pass therefore sees the same narrow weights as before.
- **Validation:** every forward pass uses the narrow weights, so `evaluate()` and `fit({ validationData })` measure the model in the dtypes it is saved in. `evaluate(dataset, { "weights": "master" })` and `predict(input, { "weights": "master" })` run a third inference pass whose reads skip the rounding. The difference is what the narrow dtypes cost, and either can be the better one: after quantization-aware training the narrow weights often score better, because training adapted to their rounding. A model without masters builds no third pass, and both options give the same results. `model.diagnostics()` lists the variables with masters (`"master-weights"`, an info).
- **Saving** (milestone 5) will write the narrow weights, which are what was evaluated, and the masters only in checkpoints (`{ "optimizer": true }`), so that training resumes without losing precision. This answers [open question 8](#open-questions).
- **Graph format 3** records `masterDType` next to `dtype` for every variable.

**Mixing dtypes:** when an op combines different dtypes (e.g. `float16` and `float32`), a promotion rule picks the result dtype. How custom dtypes take part in promotion is [open question 7](#open-questions).

## Scaled quantization

**Status:** implemented for size in milestone 4 (step 3, 2026-11-28), symmetric and per tensor or per channel; see "As built" at the end of this section. Training through quantization is done for int8 and int4 weights (2026-12-06, [the integer-weights plan](done/2026-12-06-integer-weights.md)). Integer kernels that make it faster, zero points and per-block scales are not done.

**Why plain narrow integers are not enough.** A float format carries its own exponent, so `float16`, `bfloat16` and FP8 can be calculated natively as they are. An integer cannot: real weights are not whole numbers between -128 and 127. Integer inference therefore works with a *scale*: the real value is `scale * (code - zeroPoint)`. Hardware that accelerates "int8" multiplies the int8 codes, sums them in int32, and rescales the result. A plain `int8` `matmul`, as the op set has today, only wraps on overflow and is of no use for this.

**The scale belongs to a tensor, not to a dtype.** Two int8 tensors usually have different scales. So a quantized tensor is three things: the codes (a narrow integer dtype, or a codebook), a scale, and for unsigned ranges a zero point. The scale can be one number per tensor, one per output channel, or one per block of values (MXFP4 shares a scale among 32 four-bit floats; NF4 is used with a scale per block).

**Proposed design: no new mechanism, only new ops.**

- Two primitive ops express the conversion:
  - `quantize(x, scale, zeroPoint, dtype)`: `round(x / scale) + zeroPoint`, saturated to the dtype. The result holds codes.
  - `dequantize(codes, scale, zeroPoint)`: `scale * (codes - zeroPoint)`, as a float.
- `scale` and `zeroPoint` are ordinary tensors: variables when they are learned or calibrated, constants otherwise. Their shape says whether they apply per tensor, per channel or per block.
- A quantized model is then an ordinary graph: weights are stored as codes, and each use is `dequantize` → float op → (optionally) `quantize`. It runs on every backend through the reference kernels, with the float op doing the work. That is the storage-only case.
- **The speed-up comes from the existing fusion mechanism.** A composite op such as `quantizedMatmul(aCodes, aScale, bCodes, bScale, outScale)` is defined with the chain above as its decomposition. A backend with integer hardware registers a kernel for it (int8 multiply, int32 accumulate, one rescale), and a rewrite rule replaces the chain where that kernel exists. Backends without it keep the chain. No model changes, and the conformance suite checks the kernel against the decomposition, as for every composite op.
- Training through `quantize` uses the straight-through estimator: its gradient passes through the rounding (milestone 2).

**Consequences:**

- Whether int8 is "only storage" or "also faster" is visible in `model.plan()`: a fused `quantizedMatmul` node with an integer kernel, or a `dequantize` → `matmul` chain.
- The precision optimizer chooses scales (from the value ranges it measures) as well as dtypes.
- Saved models store codes plus scales, so the size reduction is real, and no information is lost on a backend that calculates in float.

**Decided** (2026-11-28, [open question 11](#open-questions)): per tensor and per channel first; no zero point (symmetric); and the rescale as below.

**As built** (milestone 4, step 3):
- **The ops** differ from the proposal above where symmetric quantization made them simpler. `quantize(x, scale, dtype)` is a primitive op without a zero point: x / scale, calculated as kernels calculate the dtype x and scale promote to (float32 for float32 and for packed floats, float16 for float16), rounded to the nearest integer with halfway cases to the even one, saturated to the integer `dtype`, and NaN to 0. It has no gradient (the straight-through estimator is left for training through quantization). `dequantize(codes, scale)` is composite, `mul(cast(codes, scale.dtype), scale)`, so it needs no kernel: it is lowered and fused. The scale broadcasts to x (to the codes), so its shape says per tensor or per channel; per-block scales would need a reshape around it.
- **The rescale, bit for bit:** `quantizedMatmul(a, aScale, b, bScale)` is composite: the products of the codes added up as int32 (exact, and wrapping as int32 does where the sum overflows), the sum converted to the scales' dtype (rounded to nearest), times aScale (one per row, or one for all), rounded, times bScale (one per column, or one for all), rounded. Its kernels on both backends give exactly this; on a GPU too, because WGSL multiplies float32 correctly rounded and the int32 sum is converted exactly. There is no `outScale`: a result in codes would need a `quantize` after it, a later rewrite rule.
- **On a GPU**, `quantize` is generated code. WGSL divides float32 to within 2.5 units in the last place, so a quotient that close to a halfway point may give the next code; with powers of two as scales the codes are the host's (a test checks ties, saturation, NaN and infinities on the GPU and on SwiftShader).
- **Quantized files:** `Model.export(callback, { "quantize": "int8" })` (or `"int4"`) quantizes the matrices and kernels: every trained weight in a native float without a master, of two dimensions or more, which nothing in the saved graph assigns. Each becomes two variables that are not trained, `<name>/codes` and `<name>/scale` (one per channel of the last axis: a Dense layer's units, a Conv2D layer's filters; the largest magnitude over 127 or 7, in the weight's dtype), and every `read` of it in the saved graph becomes reads of the two and a `dequantize`, in the read's scope. So the file needs no new format, and a loaded model is an ordinary model that calculates with the values the codes stand for and trains only its other weights (biases, normalization). The matrices take a quarter (int8) or an eighth (int4) of their bytes. Not with `{ "optimizer": true }`: a checkpoint resumes from exact weights.
- **Training through quantization** (2026-12-06, [the integer-weights plan](done/2026-12-06-integer-weights.md)): `fakeQuantize(x, dtype)` is `dequantize(quantize(x, scale))` with the scale a quantized file would get (the largest magnitude per channel of the last axis over the largest code), and a gradient that passes straight through. A variable of int8 or int4 kept in a float master is a *scaled weight*, whose reads it follows; a precision plan makes them (`gw.precision.apply()` with `"int8"` or `"int4"`, which `suggest()` tries too), a model file holds their codes and scales, and a checkpoint their masters. On a CPU the fine-tuned model, its file and a quantized export of its masters predict the same values, bit for bit.
- **Not faster yet:** no rewrite rule turns `dequantize` → `matmul` into `quantizedMatmul`, because that would quantize the activations too, which changes results; it belongs with integer kernels that pay off (int8 dot products in WGSL, or a CPU backend with SIMD). On a GPU, int8 codes are still held in 32 bits (see the WebGPU notes in milestone 3), so device memory does not shrink either.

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

- **Dtypes:** each entry of `dtypes` says what the kernel takes and what it calculates in. A plain name, `"float16"`, means that tensors stored in that dtype are calculated in it natively. An object states the three roles separately: `{ "storage": "fp8_e4m3", "compute": "float16", "accumulate": "float32" }` is a kernel that reads FP8 tensors directly but multiplies in float16 and sums in float32. This distinction is what lets the compiler, `model.plan()` and the precision optimizer tell a real speed-up from a conversion hidden inside a kernel. The reference kernels count as `{ "storage": any, "compute": the dtype's own array type }`: they accept every dtype and calculate in float32, float64 or int32.
- **Coverage for narrow dtypes:** a node of a packed dtype is covered if the backend has a general kernel for the native dtype it widens to (float32 for small floats). A native kernel for the narrow dtype is an optimization, never a requirement.
- **Correctness of native narrow kernels:** the reference calculates in a wide type and rounds once. A kernel that calculates in the narrow dtype rounds at every step, so its result may differ by a rounding step. The conformance suite therefore gives each dtype a tolerance in units of its own spacing, not a fixed number.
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
console.table(plan.nodes);          // node -> layer, chosen kernel, stored dtype, compute dtype, layout
console.log(plan.peakMemory);       // planned peak device memory, in bytes
```

Later, autotuning can replace estimated cost with measured time, cached per device and shape.

### Backends that take whole subgraphs

Some backends take a whole subgraph instead of single kernels. The main case is the `"remote"` backend, which claims the entire graph and sends it to its peer; a third-party backend that wraps an existing engine is another. Such a backend implements `claim(graph, device)`, which returns the subgraphs it can run as one unit. The compiler hands those to the backend and selects kernels for everything else. ONNX Runtime's execution providers work the same way. This replaces the `compile(graph)` / `run(op)` sketch that the GPU plan used to contain.

## Backend interface

Every backend is a module with the same internal interface. This is the authoritative version; the [GPU plan](2026-11-27-desktop-gpu-acceleration.md#backend-module-interface-internal) refers to it.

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
//   hostMemory                  true if buffers are host memory that kernels read directly ("js")
//   alive                       false once the device was removed or lost (driver reset, GPU unplugged)
//   allocate(byteLength) -> buffer
//   free(buffer)
//   submit() -> Promise         send all work queued by kernel run() calls
//   claim?(graph) -> subgraphs  only for backends that take whole subgraphs
//   destroy()
// A device with memory of its own (hostMemory false) also has:
//   dtypes, canStore(dtype)     the dtypes it holds and calculates in
//   byteLength(dtype, count)    the bytes that many elements take on the device
//   write(buffer, values, dtype)     host values (the dtype's typed array); lands before later work
//   read(buffer, dtype, count) -> Promise<values>   resolves after the next submit()
//   copy(source, target, byteLength) queued like kernel work
//   maxBindings                 the most buffers one kernel can bind (fused groups are split to fit)
```

- **Choosing a backend:** `addResource({ "backend": name })` selects the module by name. `"backend": "auto"` asks each local backend's `isAvailable()` in order of speed and takes the first that answers yes: `"cuda"`, `"rocm"` or `"oneapi"` if their packages are installed, then `"webgpu"`, `"webgl2"`, `"webgl"`, `"wasm"`, `"js"`. (The place of `"directx"`, `"vulkan"` and `"metal"` in that order is decided with their design.) It never picks `"remote"`. `listResources()` shows which backend was picked. A named backend is the only one asked, because asking a GPU backend loads its runtime.
- **Values in, values out:** `write` and `read` take a dtype's host values, not bytes, so that the device chooses how to store each dtype (WebGPU stores a bool in a 32-bit word, because WGSL cannot address single bytes). The dtype registry still gives the values their meaning, so the interface does not change when dtypes are added.
- **One submission per step:** a kernel's `run(inputs, outputs)` is synchronous and only queues work (for WebGPU, commands in a shared encoder). The executable calls `submit()` once per step. Only `read` and `submit` wait for the device.
- **Transfers between devices** go through host memory at first: `read` on one device, `write` on the other. Direct transfers can be added later for pairs that support them.
- **Kernel generator:** GPU backends get most of their kernels from a generator in the core (`src/core/kernelgen/`), and hand-tune only the heavy ops. See [Generated and hand-tuned kernels](#generated-and-hand-tuned-kernels).

### Failures

- **Out of memory:** a failed allocation rejects the running `fit`, `evaluate` or `predict` with an `OutOfMemoryError` that names the resource and the bytes requested. `model.plan()` reports the planned peak memory, so the limit can be checked before training.
- **Device lost:** running calls reject with a `ResourceLostError`. Variables that existed only on that device are gone. Recovery is from the last checkpoint (see [Saving, loading and export](#saving-loading-and-export)); with several resources, the primary still holds the weights (see [Multiple resources](#multiple-resources)).

### Calls and concurrency

- **One call at a time per model:** `fit`, `evaluate`, `predict` and `export` on the same model run in the order they were called. A `predict` issued during `fit` (for example from `onEpochEnd`) runs between two training steps and sees the weights of the last finished step.
- **Several models on one resource** share the device. Their steps are interleaved; each model has its own memory plan, so their combined peak memory is the sum.
- **Not blocking the page:** `"js"` computes on the thread that called it. `fit` gives control back to the event loop between steps, so timers and rendering still run, but a long step still blocks. With the resource option `threads`, worker threads share its heaviest kernels' work; the calling thread waits for each step where it may block, and on a page's main thread, which may not, it waits asynchronously (`Atomics.waitAsync`, decided on 2026-12-01): the workers compute every shared kernel, a step returns a Promise, and the page runs while they compute. Only the small kernels, below the threads' threshold, still run on the page's thread. To keep a page responsive, run GradWeaver in a worker and reach it as a [remote peer](#remote-peers) over `postMessage`; no separate mechanism is needed.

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
12. **Prepare weights:** upload them and, if a kernel asks, repack them into its preferred layout. The canonical copy is what gets saved and exported. A step's work on its weights alone (their casts to bfloat16, a batch normalization's square root of its variance) is done at its first run and kept until a weight it reads is written (`compile.hoisting`, since 2026-12-29: [its plan](done/2026-12-29-work-on-weights-kept.md)).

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
- **The reference is the interpreter, not the `"js"` backend.** The plain interpreter (`run()` with the reference kernels, one node at a time) never fuses, and everything else is compared with it. The `"js"` backend itself does fuse: it has an emitter that generates JavaScript, and its generated kernels are required to give bit-for-bit the interpreter's results. (An earlier version of this plan kept `"js"` unfused. Fusing there made the default backend several times faster, and gave fusion a place where it can be tested exactly.)

Rewrite rules remain the way to fuse *named* patterns that have a hand-tuned kernel, such as `matmul` + `add` + `relu` → `denseRelu`. They run first (step 3), so the heavy ops are taken before element-wise fusion groups what is left.

## Precision optimization

A separate component, designed in its own plan ([2026-12-01-precision-optimization.md](done/2026-12-01-precision-optimization.md)), helps choose dtypes that make a model smaller and faster while keeping it accurate:

- **Inputs:** a trained model, a dataset for calibration and validation, the target resources, and a goal, such as "at most 0.5% lower accuracy" or "at most 50 MB".
- **Analysis:** the value range of each tensor; how much the loss and metrics change when each tensor is stored in a narrower dtype; and which dtypes have fast kernels on the target devices (from the kernel registry).
- **Output:** a *precision plan*: a dtype for each weight and activation, which users can inspect and edit before applying it.
- **Applying the plan:** convert directly (post-training quantization), or fine-tune with the plan active (quantization-aware training). Because every backend supports training, fine-tuning is available everywhere.

```js
const { plan } = await gw.precision.suggest(myModel, {
    "data": valDataset,
    "resource": "gpu0",
    "goal": { "maxMetricDrop": 0.005 }
});
const smaller = await gw.precision.apply(myModel, plan);   // a new model; myModel stays
await smaller.fit(trainDataset, { "epochs": 1 });          // fine-tuning with the plan active
```

The core only provides what this component builds on: the dtype registry, a dtype on every tensor in the graph, conversion ops, and master weights.

## When a backend lacks a kernel

At compile time, never partway through training:

1. Lower the op into simpler ops (pipeline step 5).
2. If that is not enough, apply the fallback policy, set per model in `compile.fallback`:
   - `"error"` (default): fail with a message naming the missing ops and the backend.
   - `"resource:<id>"`: run the unsupported subgraphs on another resource, usually `"js"`, with explicit transfers between devices. Slow, so only on request. (As built: a resource of this instance, of any backend; each unsupported op runs there as a step of its own, values moving through the host. A model on another instance's resource has that instance fall back to its own CPU.)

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
3. The gradients are sent to the primary in canonical dtype and layout. The primary averages them, weighted by the number of samples in each share. (Where losses have weights, each share has divided by the mean weight of the whole batch, which the primary calculates first.)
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

A remote resource is a resource of **another GradWeaver instance**, reached over the network. No other kind of server is supported, which keeps compatibility checks simple. The library does no networking itself: the application opens the connection and hands GradWeaver a channel (see the [GPU plan](2026-11-27-desktop-gpu-acceleration.md#phase-4-remote-resource-with-distributed-training)). The rules that concern the core are:

- **Handshake:** when they connect, the two instances exchange their library version, wire protocol version, ops (name and version), dtypes (name and definition version) and the features of the offered devices.
- **What must match:** the wire protocol version, and every op and dtype the model's graph uses. `model.create()` checks this and fails with a list of what the peer lacks. Library versions may differ.
- **What may differ:** kernels, rewrite rules and backends. The peer receives the hardware-neutral graph, in the same serialized form as a saved model, and compiles it for its own device.
- **No code crosses the network.** Custom ops and dtypes travel by name and version, so a plugin that defines them must be installed on both sides. Custom layers need nothing on the peer, because a layer is only ops by the time it is sent.
- **Data:** the instance that runs `fit` loads the batches and sends each peer its share.

Model parallelism (placing layers on different resources) is the option `distribution: "sections"`, since 2026-12-10: the graph is cut into one per resource before it is compiled ([the distributed training plan](2026-12-10-distributed-training.md#sections-cutting-the-model)).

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
- A scope helper like TensorFlow.js's `tf.tidy` is only needed if eager mode is added ([open question 2](#open-questions)), because only eager code creates many temporary tensors in user code. Eager ops came without one (2026-12-28, [the eager ops' plan](done/2026-12-28-eager-ops.md), decision 4): JavaScript's `using` frees a block's tensors at its end, which a scope helper was for.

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
- **Narrow weights:** a variable with master weights is saved in its own dtype (the master rounded), which is what every forward pass and `evaluate()` used. Loading such a model for training starts new masters from those values.
- **Checkpoints:** `export(callback, { "optimizer": true })` also writes the optimizer state, the float32 masters of narrow variables, the step counter and the random-generator counters. Loading such a file resumes training where it stopped. To checkpoint during training, call `export` from `onEpochEnd`; `fit` waits for a callback that returns a Promise, so no separate checkpoint option is needed.
- **Loaded models** can run `fit`, `evaluate`, `predict` and `export`. They cannot be re-wired with `connect`, because the file holds a graph, not layer objects; a `Nested` layer holds one, or any model, in another (2026-12-31, [a model inside another](done/2026-12-31-nested-models.md)): its passes copied into that model's graph, cut after the layers its `outputs` name, its weights the new model's own, frozen or trained, which is how an imported network is fine-tuned under a new last layer. A model that uses custom ops or custom-codec dtypes needs their plugins installed; a model that only uses custom *layers* needs nothing.
- **PyTorch:** `export(callback, { "format": "pytorch" })` writes two files: a generated Python file that defines an `nn.Module`, with one submodule per layer, and the weights as a safetensors file. The callback's second argument names the file each chunk belongs to (`model.py`, `model.safetensors`; the native format writes a single `model.gw`). Ops without a PyTorch operator are exported through their decomposition.

**As implemented** (2026-11-28, `src/model/file/`, `saveParts()` and `rebuildModel()` in `src/model/build/saved.js`):
- **The file** `model.gw`: the bytes `GWMODEL\n`, the length of the header as a 32-bit little-endian integer, a JSON header, then the values of the variables, little-endian, in the header's order. The header holds the file format (1) and library version, the saved part of the graph (graph format 3, with op versions and codebook levels), which of its nodes are what, the optimizer's settings, the training counters of a checkpoint, and every variable's name, role, dtype, shape, offset and byte length. `export` streams it: the header, then one chunk per variable (at most 16 MB each), waiting for a callback that returns a Promise. `load` and `loadWeights` read bytes, a `ReadableStream` or an async iterable of chunks, check the header and the graph before reading any values, and refuse a truncated file, one that goes on after its last variable, and one whose description does not fit its graph.
- **What is saved:** the nodes that the layers, losses and metrics made, which is everything the model's parts need: the inputs and targets, the training, inference and master passes (shared nodes once), the losses of each pass, and the metrics. The model build is split so that this part is made first. The loss sums, the objective, the backward pass and the optimizer's update follow from it and are built again on load, by the same function as for a new model, in the same order. That is why a resumed checkpoint trains bit for bit like the uninterrupted model; tests compare on the CPU and on the GPU.
- **Deviation:** the optimizer's update rule is not saved as a graph. A built-in optimizer is saved as its settings and created again; a class of the user's own, or a learning rate given as a function, cannot be saved. A model loaded without an optimizer then predicts and evaluates but does not train until `load` is given one.
- **Values:** every weight in its declared dtype (fp8 takes a byte per weight), and metric accumulators not at all (they start at zero). A checkpoint (`{ "optimizer": true }`) adds the float32 masters, the optimizer's state (the variables the rebuilt part declares, matched by name and shape on load, so that another optimizer starts afresh) and `{ step, epoch }`, from which the learning-rate schedule and the shuffled order continue.
- **Replacing at load:** `losses` (with `lossWeights`, which default to 1) and `metrics` are emitted anew on the loaded graph, and the saved ones are left out when the graph is read, so that the new ones can take their names.
- **Quantized files** (`{ "quantize": "int8" }` or `"int4"`): the matrices as integer codes and a scale per channel, and the saved graph reading them through `dequantize`; see [Scaled quantization](#scaled-quantization). The file format is unchanged.
- **Older op versions** (2026-12-08, step 2 of [the solid-backends plan](done/2026-12-08-solid-backends.md)): an older version of an op stays defined and may give `upgrade(ops, inputs, attrs)`, the same computation with the ops of today; `rebuildModel()` puts it in place of each such node before anything is built on the graph (`src/model/build/upgrade.js`). A model with a node of an older version without one is refused by `load()`, which says why: its graph reads, but it cannot be compiled.

**PyTorch, as implemented** (2026-11-29, `src/model/pytorch/`):
- **Made from what a saved model holds** (`savedModel()`, shared with the native writer), so a quantized model and a loaded one export as any other. `model.py` defines `class Model(nn.Module)`: one submodule per layer holding its weights (a variable `dense_1/kernel` is `self.dense_1.kernel`, key `dense_1.kernel` in the state dict and the safetensors file), trained float weights as parameters, the rest (running averages, quantized codes) as buffers; `forward()` is the inference pass, what `predict()` computes, one statement per node with a comment per layer; and `load(path)`. Non-scalar constants (a causal mask) are buffers in the safetensors file; scalars are written as numbers.
- **Exact where it can be:** every operand is taken in its node's dtype before PyTorch calculates, so results have GradWeaver's dtypes rather than PyTorch's promotions; images stay channels last (permuted around each convolution), with TensorFlow's "same" padding written out; an index that names no row gathers zeros, as in GradWeaver. Composite ops have direct counterparts (softmax, layer and batch normalization) or are written as their decompositions. Results agree with `predict()` within float32 precision (one unit in the last place for a small Dense model); a backward pass in PyTorch reaches every parameter, so the module can be trained on.
- **Dtypes:** every dtype PyTorch has (float16, bfloat16, the fp8 formats, whose codes are PyTorch's bits; integers; bool). Packed integers are kept in the native integer that holds them (int4 codes in int8). A model that calculates in a dtype PyTorch lacks (float6, a codebook) is refused, naming the layer, and so is a model whose inference pass holds an op of training steps (`randomUniform`, the gradient ops).
- **Tests** run exported models in PyTorch (the Python of `.venvs/pytorch/`, which `npm run dependency` makes, or of `GRADWEAVER_PYTHON`; skipped without torch): Dense layers with every activation, convolutions with odd sizes and strides, pooling, batch normalization, dropout, a Transformer block with causal and padding masks and token inputs, several inputs and outputs, a custom layer's reshapes, slices, transposes and `dim`, quantized int8 and int4 weights, narrow weights, and transposed convolutions. CI installs CPU PyTorch for them.
- **Not yet:** the training pass (dropout and batch statistics in train mode), and models that compute in packed floats.

## Testing

- **Conformance suite**, exported so plugin authors can run it on their kernels:
  - every kernel on every available backend vs. the JS reference, with randomized shapes, within tolerance;
  - every composite-op kernel vs. its decomposition;
  - generated fused kernels vs. the unfused chain, for randomly built chains;
  - every gradient vs. numerical finite differences.
- **Model tests:** the README example trains on every available backend, and the loss after N steps agrees across backends within tolerance.
- **Leak checks:** no device allocations remain after each test.

## Public API changes

The user-facing API below is declared in `src/index.d.ts` (one file per namespace in `src/types/`), which is the spec; `examples/` shows it in use. The extension API (`ops.define`, `registerKernel`, `registerRewrite`) is declared since milestone 6; the precision API is added in milestone 9.

Conventions that hold across the whole API:

- Every class is created with `new` and takes one options object.
- Anything that touches a device returns a Promise.
- Options have defaults wherever a sensible one exists. A model needs only `inputs`, `outputs`, `losses` and `optimizer`; without `resources` it runs on a `"js"` resource that is added automatically.
- Layers, losses, metrics and activations are all written with the same op builder, so custom ones run on every backend.
- Tensors and models hold device memory and are freed with `dispose()` or `using`.

Additions compared with the first draft of the declarations, including those from the [GPU plan](2026-11-27-desktop-gpu-acceleration.md#phase-0-core-prerequisites) (`Tensor.data()`, `Tensor.dispose()`, extended `ResourceOptions`, `backend.removeResource`):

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
- `ops.Variable.masterDType`, and `{ "weights": "master" }` for `evaluate` and `predict`, for master weights (see [Data types](#data-types)).
- `model.diagnostics(resourceId)`: a list of what the compiler has to tell about a model on a resource, each with a level (`"warning"`, `"info"`), a stable code, a message, and the dtype, ops and layers it is about. For example, `"dtype-widened"`: fp8_e4m3 is calculated in float32 there, so the results are fp8's but the speed is float32's. `errors.CompileError` carries the same kind of list (level `"error"`) for a model that cannot be compiled, with every problem rather than the first. These are the "warnings" of the conversion rules in [Data types](#data-types); the library prints nothing by itself.
- Dtypes: `new Tensor(data, shape, { "dtype": "float16" })`, `tensor.dtype`, `tensor.data(dtype?)`, `tensor.bytes()`, `Tensor.fromBytes(bytes, shape, dtype)`, the classes `gw.dtypes.Integer`, `gw.dtypes.Float` and `gw.dtypes.Codebook`, and `gw.dtypes.list()`. A dtype is accepted as its name or as one of these objects.
- Memory: `Symbol.dispose` on tensors; `model.dispose()` and `Symbol.asyncDispose` on models; `gw.memory()`.
- From [precision optimization](#precision-optimization) (milestone 9): `gw.precision.planOf()`, `apply()` and `suggest()`.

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
    js/  webgpu/  webgl/ (both WebGL backends)  remote/
  layers/  activations/  initializers/  losses/  metrics/  optimizers/  data/  model/
```

The source follows this layout, with three exceptions: the error classes are one file (`src/errors.js`), the public `gw.backend` functions are in `src/backend/registry.js` next to the kernel registry (`src/backend/kernels.js`), and `Tensor` is in `src/core/tensor.js`.

**As built** (restructured on 2026-11-28; the full tree is under "Source layout" in `AGENTS.md`): files hold one concern each, at most 250 lines, and a module that grew into several is a folder whose `index.js` is its surface. `core/` has `dtype/`, `packed/` (one codec per file), `graph/`, `compiler/` (with `program/`: building, simplifying, folding and lowering a program) and `runtime/` (`executable/` and `variables/`). `kernelgen/` did not become a folder: element-wise fusion is `core/compiler/fusion.js`, and each backend has its emitter (`backend/js/emit.js`, `backend/webgpu/wgsl/elementwise.js`). `ops/definitions/` and `ops/reference/` have one file per family of ops, of the same name in both. Each backend has a `kernels/` folder; WebGPU also has `device/`, `dtypes/`, `wgsl/` (shader source) and `shaders/`. `model/` holds `Model` and its parts, with `build/` (the model's graph) and `file/` (the native format).

## Milestones

1. **Graph and reference execution (done):** `Tensor` with `dispose()`, `using` support and `gw.memory()`; the dtype registry with all typed-array dtypes, `bool`, and the packed dtypes (FP4, FP8, bfloat16, 4-bit integers, codebooks); the IR with variables, the op registry, and JS reference kernels for the ops the README example needs, plus an interpreter that runs a graph on `"js"`. Also the project basics: package entry points (`exports`, `types`), a `node:test` runner, and CI that runs lint and tests.
   Minimal op set: `constant`, `read`, `assign`, `dim`, `cast`, `reshape`, `transpose`, `broadcastTo`, `matmul`, `add`, `sub`, `mul`, `div`, `neg`, `abs`, `sqrt`, `exp`, `log`, `relu`, `greater`, `select`, `reduceSum`, `reduceMean`.
   (`broadcastTo` and `dim` are needed by the gradients of the reductions; `exp` and `log` by Adam's bias correction and by PSNR.)
   As built: there is also an `input` op for values fed into a graph. Variables start from an `initialValue` or zeros until initializers arrive in milestone 2. Op definitions have no `grad` or `decompose` yet; those come with autodiff (milestone 2) and composite ops (milestone 4). Tensors live in host memory only, so the `FinalizationRegistry` only keeps `gw.memory()` correct for now.
2. **Training (done):** autodiff; wiring (`connect`, `Input`, `share`); layers built through the op builder; losses, metrics and Adam as ops; `Dataset`; `fit`, `evaluate`, `predict`. **Done when** the README example trains on `"js"`: it does, as a test (`tests/unit/model/model.test.js`) with made-up data in place of the fetched files.
   As built:
   - **One graph object holds every kind of step.** The training pass, the inference pass, their losses, the metric updates and the optimizer all live in one `Graph` and share its variables and inputs. A run executes only the nodes its fetches and assignments depend on, and names the `assign` nodes that take effect, so the training and inference graphs of this plan exist as parts of one object. The rule "a variable is assigned once per step" is therefore checked when a step runs, not when a node is added.
   - **Metric values lag by design of the step.** Reads see start-of-step values, so a metric's `result` is fetched in a run of its own after the update, not in the same run.
   - **Gradients of narrow dtypes are kept wide.** The gradient of a packed-dtype tensor has the native float it widens to, so it is not rounded to the dtype's few values. A `cast` passes the gradient straight through, which gives the straight-through estimator for quantization.
   - **Random numbers** are Philox4x32-10, checked against its published test vectors. Each variable draws from its own stream, keyed by the initializer's seed and the variable's name, so starting weights depend on layer names and not on creation order.
   - **`share()`** creates a node whose prototype is the original layer, so it sees the original's options and variables. A layer that is shared must keep its state in ordinary properties, not private fields.
   - **Default names** come from a static `typeName` on built-in classes, because the build shortens class names.
   - **Not yet:** regularizer helpers beyond `context.addLoss`. (Per-sample weights were added on 2026-12-10. Master weights for narrow-dtype variables were added on 2026-11-28; see [Data types](#data-types).)
3. **Kernel registry and compiler (done; WebGPU's open items are listed below):** the backend interface, kernel selection, lowering, memory plan, graph serialization and hashing, compile cache, `model.plan()`, conformance suite; the kernel generator (kernel IR, element-wise fusion) with its first emitter, WGSL. The WebGPU backend ([GPU plan](2026-11-27-desktop-gpu-acceleration.md#phase-1-webgpu-backend-in-the-browser), Phase 1) is built on this.
   As built:
   - **Backend interface:** `src/backend/js/index.js` is the first backend module (`name`, `interfaceVersion`, `isAvailable`, `createDevice`). A resource owns a device; device allocations are counted per resource in `gw.memory()`.
   - **Kernel registry** (`src/backend/kernels.js`): `registerKernel` with `dtypes` (names, or `{ storage, compute, accumulate }`), `requires`, `supports`, `cost` and `create`; selection by lowest cost with ties broken by name; forced kernels through `compile.kernels`. Every reference kernel is registered as a general `"js"` kernel, and `js.matmul.rows` is the first alternative kernel (same additions in the same order as the reference, so the same bits, about twice as fast).
   - **Executable** (`src/core/runtime/executable/`): planning when it is created (program, fusion, coverage check), preparation at the first run per batch size (shapes, kernels, memory plan). It replaces the interpreter inside `Model`.
   - **Program** (`src/core/compiler/program/`, pipeline step 2): only needed nodes, merged duplicates, constant folding, and removal of ops that do nothing. Only exact simplifications: `x + 0` is kept because it turns -0 into 0, and `-(-x)` is kept for saturating dtypes.
   - **Fusion** (`src/core/compiler/fusion.js`, step 6) with a **JavaScript emitter** (`src/backend/js/emit.js`). A fused group is described by its member instructions, its inputs and its outputs; this is the kernel IR for element-wise work, and an emitter turns it into source text. The emitter reproduces what storing each intermediate in a typed array does (rounding to float32, wrapping to int8, ...), which is what makes the results exact. Where `new Function` is not allowed (a strict content security policy), fusion is skipped and the reference kernels run.
   - **Memory plan** (step 10): buffers are assigned by lifetime and reused within a step and across steps; a step allocates once per batch size. Passthrough ops (`reshape`, `stopGradient`) share their input's memory and need no kernel.
   - **`model.plan()`** lists units with op, layer, kernel, stored and compute dtype, and the step's memory. Nodes record the layer that emitted them (`node.scope`).
   - **Serialization and hashing** (`src/core/graph/serialize.js`): a graph as JSON-compatible data and back, and a 64-bit fingerprint.
   - **Measured** on the README model (128 → 128 → 10, batch 32), per training step: 11.8 ms with the interpreter, 2.5 ms compiled (4.6 times faster). Fusion alone gives 2.4 times; the faster `matmul` the rest. The 222 graph nodes of that step become 103 instructions after simplifying and 46 units after fusion.
   - **Tests** compare compiled steps with the interpreter bit for bit: every element-wise op for every pair of native dtypes, random graphs, the fast `matmul`, and 25 training steps of a model.
   As built for WebGPU (started 2026-11-28; tested on Windows with NVIDIA and AMD GPUs, in Node through Dawn, the `webgpu` package, and in Chromium through Playwright; also on SwiftShader, Chromium's software GPU, which CI uses):
   - **The backend** (`src/backend/webgpu/`) calculates in float32, int32, uint32 and bool, and runs narrower dtypes widened (see [Data types](#data-types), "As built on WebGPU"). Its device keeps one command encoder; kernels record dispatches into it, and `submit()` sends them and checks the device's error scopes, so an invalid shader or a failed allocation becomes an error instead of passing silently. It finds WebGPU as `navigator.gpu` (browsers, Deno) or, in Node, through a dynamic import of the `webgpu` package, which stays outside the bundle.
   - **Kernels:** a WGSL emitter for fused element-wise groups, which also gives every element-wise op a kernel of its own; a tiled `matmul` (16 × 16 tiles in workgroup memory); `reduceSum` and `reduceMean` (one invocation per result for short sums, a workgroup per result for long ones); and one gather shader for `transpose` and `broadcastTo`. Shapes are written into the shaders as constants, so a new batch size compiles new shaders (cached by source).
   - **Placement** (`src/core/compiler/placement.js`): every instruction of a step runs on the GPU or on the host. A GPU has no float64, and the built-in losses, metrics and Adam use it for their scalar sums, so the "error" default of the [fallback policy](#when-a-backend-lacks-a-kernel) would leave WebGPU unable to train any model. Instead, work that the device cannot do exactly runs on the host with the `"js"` kernels: float64, formats wider than the device's types, and sums of saturating packed integers. So does small work (a few scalars, without the batch dimension) whose inputs the host already has, such as Adam's step counter and bias correction. Fusion groups each side on its own. `model.plan()` shows which side runs what (`js.*` or `webgpu.*` kernels). This answers [open question 4](#open-questions) for this case only: the policy for kernels missing on a device is still open.
   - **Phases:** a step on a GPU is cut where host work needs a value the device computed. Writing to the device needs no wait; reading back does. For the README model, every step waits once, at its end, where the losses are read anyway (a test counts the submits).
   - **Variables stay on the device** (`DeviceVariableStore` in `src/core/runtime/variables/device-store.js`): each value lives on the host, the device or both, and moves when the other side asks for it. Initializers still run on the host, so starting weights are the same on every device.
   - **Results** agree with the interpreter within float32 precision (WGSL adds in float32 and in another order, rounds an integer operand to float32 before it calculates, and its exp, log and division are accurate to a few units in the last place); integer results are exact. Rounding to a narrow dtype is exactly the host's, checked bit for bit on ties, limits, NaN and ±0, except for bfloat16's subnormals, which a GPU may flush to zero like any float32 subnormal. Conversions from float to integer follow typed arrays for every float32, NaN and infinities included.
   - **Tests:** the cases are in `tests/cases/webgpu/`. `tests/gpu/webgpu-*.test.js` run them in Node and skips itself where there is no GPU; `tests/browser/browser-webgpu.test.js` runs them in Chromium through Playwright, on the GPU and on SwiftShader. They compare with tolerances, and exactly where results must be exact. This meets the Phase 1 condition of the [GPU plan](2026-11-27-desktop-gpu-acceleration.md#phase-1-webgpu-backend-in-the-browser) in Chromium (Playwright's build, not branded Chrome).
   - **Measured** on a 3-layer Dense network (Adam, an NVIDIA Ampere GPU through D3D12): width 128 and batch 32, 0.7 ms per step (the CPU: 4.9 ms); width 1024 and batch 256, 6 ms per step (the CPU: 2.2 s). The first steps compile the kernels, which takes longer than a tiny model's whole training.
   Still open in this milestone:
   - **WebGPU:** calculating natively in float16 with `shader-f16` (today it only stores in it); storing 8-bit types four to a 32-bit word, so that they save memory; shapes as shader parameters, so that a new batch size does not compile new shaders; choosing an adapter (the `device` option, "not implemented yet"); tuning `matmul` further (see GPU speed below); and testing in Firefox and Safari.
   - **Lowering** (step 5) has nothing to do yet: composite ops arrive in milestone 4.
   GPU speed, step 1 (2026-11-29: convolution):
   - **Measured first** (`tests/bench/kernels/kernels.mjs`, kernels one at a time at the shapes of `cifar10-cnn`, an NVIDIA Ampere GPU through D3D12): of a training step's 45.5 ms, 32.6 went to `conv2dKernelGradient` (a workgroup per kernel element, walking 32,768 positions with strided reads), 5.9 to `conv2dTranspose` and 1.0 to `conv2d`.
   - **The gradients as tiled products** (implicit GEMM, `shaders/conv-tiled.js` on a template, `tiled.js`, whose operands are read through index functions): `conv2dTranspose` in one pass; `conv2dKernelGradient` cut into chunks along its long sum, which run side by side into scratch memory and are added up in a second pass, at most about 4096 workgroups so that the scratch stays a few MB. Per step: the kernel gradients 32.6 to about 1.2 ms, the transposes 5.9 to about 0.9 ms. `conv2d` itself stays direct: there the tiled product (one result per invocation, index arithmetic on every load) is slower than invocations that share each load of the image.
   - **Result:** `cifar10-cnn` trains in 5.6 ms per step instead of 45.5 (8.2 times faster), `mnist-cnn` in 3.3 instead of 19.2 (5.8 times), at 7 MB more peak memory (the chunks' sums). Results agree with the interpreter within float32 precision; both kinds of shader stay registered and tested.
   GPU speed, step 2 (2026-11-29: several results per invocation):
   - **Register blocking** in the tiled template (`tiled.js`), which `matmul`, `dense` and `quantizedMatmul` now use too: each invocation computes a block of up to 4 × 4 results and keeps them in registers, so each value it reads from workgroup memory serves up to 4 results instead of one. A product takes the largest block its sizes allow (4 from 64 on, 2 from 32 on), then halves it until the product makes 256 workgroups (the device's `parallelWorkgroups`; WebGPU does not tell how many a GPU runs at once): for a small product with a long sum, keeping the GPU busy gains more than the reuse. The kernel gradient takes the largest blocks, and gets its workgroups from its chunks.
   - **`conv2d` is tiled now:** up to 3 times faster than the direct shader at the shapes of `cifar10-cnn` and at wider layers. The direct shader is still preferred for the transposed convolution of an image of fewer than 8 channels, whose tiles would be mostly padding: the gradient with respect to a model's input image, which training does not compute.
   - Per step of `cifar10-cnn` (`tests/bench/kernels/kernels.mjs`): the kernel gradients from about 1.2 to 0.5 ms, the transposes from 0.9 to 0.45, `conv2d` from 1.0 to 0.5.
   - **Result:** `cifar10-cnn` trains in 3.7 ms per step instead of 5.6 (1.5 times faster), `mnist-cnn` in 2.4 instead of 3.3. Networks of Dense layers train as before: their products are a small part of a step (the largest, [128, 3072] × [3072, 512], takes about 0.33 ms of cifar10's 3 to 3.5). A test runs every product on a device that asks for one workgroup, which gives the small products of the tests the largest blocks.
   GPU speed, step 3 (2026-11-29: long sums split into chunks):
   - **Split products** (`shaders/split-product.js`): a product of few tiles with a long sum keeps the largest blocks and cuts its sums into chunks that run side by side, writing partial sums into scratch memory; a second pass adds them up and stores each result (with `dense`'s bias and activation, `quantizedMatmul`'s scales). `matmul`, `dense` and `quantizedMatmul` have split kernels, preferred for sums of at least 512 terms in products of at least 2^21 multiplications (below those, the second pass costs what the chunks gain); the kernel gradient moved onto the same code.
   - **Memory:** step 2 had broken the kernel gradient's bound on its partial sums: 4096 workgroups at most, with blocks of 4 × 4, let them grow to 16 KB per workgroup, 36 MB for a layer of 128 channels to 128 at batch 128. A split now keeps 2^21 partial sums at most (8 MB), however wide the layer, which a test checks; the cifar10-cnn layers keep their splits of step 2.
   - **Measured** (`tests/bench/kernels/kernels.mjs`): [128, 3072] × [3072, 512], the first layer of the `cifar10` benchmark, from about 0.34 to 0.17 ms (0.32 to 0.09 when 20 of them run in one step, which times small kernels more precisely); [128, 1024] × [1024, 64] from 0.05 to 0.02; [64, 4096] × [4096, 64] from 1.2 to 0.2.
   - **Result:** the training benchmarks are unchanged within their noise, which reaches 30% from run to run (the GPU's clocks): a step of a Dense network is mostly host work. A step that does nothing on the GPU costs 0.13 ms (submit, a small sum, a read back), while `mnist` takes about 1 ms per step, and its products a few hundredths of that. Peak memory: 0.6 to 5 MB more for the partial sums.
   GPU speed, step 4 (2026-11-29: the next batch loaded while a step runs):
   - **Overlap:** a pass over a dataset used to load and stack a batch only after the step before it had finished, so the GPU idled while the host prepared data, and the host while the GPU computed. On a device with memory of its own, a pass now asks for the next batch as soon as a step has started (`src/model/batches.js`): the step is submitted first, and the loader runs while the GPU computes. A batch asked for ahead is freed if the pass ends early; a loader's error is thrown when its batch is due, never as an unhandled rejection. On "js" nothing would overlap, and batches are asked for when due.
   - **Result** (400 steps, alternating with the version before): `mnist` 0.96 → 0.82 ms per step, `cifar10` 2.75 → 1.8, `mnist-cnn` 2.4 → 1.9, `cifar10-cnn` 4.1 → 3.3, with the same results. The CIFAR-10 tutorial trains in about 10 seconds, MNIST in about 5, Shakespeare in about 12.
   GPU speed, step 5 (2026-11-29: steps that follow each other):
   - **Measured first:** in `cifar10-cnn`, the host waited for the GPU 40% of the time, and recorded and sent a step's work (0.6 ms of its 3.3) while the GPU had nothing to do; `mnist` keeps the host busy all the time (stacking batches, creating tensors, recording commands), so it is bound by the host instead.
   - **A step's turn on the device** (`inTurn`) ends at the submit of its last work, where its plan allows it (`endsTurn`, `turnEndOf()` in `device-phases.js`): one phase that sends work, and host work after it that reads only what it reads back (the losses, summed in float64 on the host), the values it computes, constants, and variables that only the host holds and only that work reads (a metric's float64 sums), which the run then reads after the submit. The run copies the results the host has, gives the variables on the host whose values it has their new values, and lets go of the plan's records but those it sets afterwards; the next step may then record and send its work while this one waits for its losses. What a step does after its turn runs after the step before it has done so (`tails` in `device-run.js`): two steps can have their results in the same tick, and without that order the second overwrote the first's results, which a test with a metric catches. Each read takes a staging buffer of its own (since step 6, from those the device keeps), so steps in flight do not share them.
   - **The pass** (`src/model/pass.js`, out of `runner.js`) starts the next step before it reads the losses of this one, without an `onBatchEnd` callback, which is promised its batch's losses, the metrics so far, and the model as its batch left it. A step that has failed by then (its data) stops the pass before the next one starts, so that no later batch trains; a training step is counted when it starts (the next one takes its learning rate and random numbers from that count), and a failed one gives its count back. The training benchmark now times a `fit()` without callbacks.
   - **Result** (400 steps, alternating with the version before): `cifar10-cnn` 3.3 → 2.3 ms per step, `mnist-cnn` 1.8 → 1.15, `cifar10` 1.7 → 1.4, `mnist` about the same at 0.81 (bound by the host), with the same results. The tutorials, which have metrics: Shakespeare 12 → 7 s, MNIST 4.1 → 3.3, CIFAR-10 10 → 9 (its loader keeps the host busy).
   - **Next:** less host work per step for small models; shapes as shader parameters, so that a new batch size does not compile new shaders; one kernel for attention; arithmetic in float16; split sums for `conv2d` and `conv2dTranspose` where theirs are long (wide layers).
   GPU speed, step 6 (2026-11-29: less host work per step):
   - **Measured first** (a CPU profile of `mnist`, bound by the host): a third of the host's time went to recording and sending the GPU's work, which grows with the number of dispatches (37 per step), a fifth to creating and checking tensors (`inferDType` alone 7%), 15% to stacking batches, 3% to creating a staging buffer for every read-back.
   - **Fewer dispatches:** fusion merges the groups of an instruction's inputs where that makes no cycle (`src/core/compiler/fusion.js`). Chains that start apart and meet were separate groups before: an optimizer's update, from a gradient and from variables, took four kernels per variable, and is one now. And an exact simplification lets an element-wise op take an input that `broadcastTo` made larger as it was, where its result keeps its shape: the full-size copy goes. The `mnist` step went from 37 dispatches to 24, and `cifar10`'s peak memory from 41.7 to 35.2 MB (the optimizer's values in between).
   - **Less work per dispatch and tensor:** `inferDType` finds a typed array's dtype by its prototype before it asks for its type's name; the device keeps up to 4 staging buffers per size for read-backs; stacking compares dtypes by name before it looks them up.
   - **Result** (400 steps, alternating with the version before): `mnist` 0.84 → 0.70 ms per step, `cifar10` 1.4–1.55 → 1.2, `mnist-cnn` 1.15 → 1.1, `cifar10-cnn` about the same (bound by the GPU), with the same results.
   - **Next:** in-place updates (an optimizer that writes a variable's new value into its buffer, instead of the 12 copies per `mnist` step that `setDevice` makes now); `matmul` that reads a transposed operand as it is (three `transpose` kernels per step of a Dense network); shapes as shader parameters; one kernel for attention; arithmetic in float16; split sums for wide convolutions.
   GPU speed, step 7 (2026-11-29: in-place updates):
   - **Measured first:** skipping the copies that `setDevice` makes of every assigned value (12 per `mnist` step, 38 MB of traffic per `cifar10` step) made `mnist` 5% faster and `cifar10` 5–10%; the convolutional networks not at all. The larger gain is memory: the plan held a buffer for every new value of a variable, the optimizer's moments included.
   - **In place** (`src/core/runtime/executable/in-place.js`): an assignment whose value a fused unit on the device computes after every other reader of the variable (none through a view, and no swap that copies the variable's read aside at the end) has the unit write into the variable's own buffer, which the run gives the value's record. WebGPU does not bind one buffer twice in a dispatch where one binding writes, so the unit reads the variable's old values through the binding it writes (`aliases` of the unit, in the WGSL emitter and its kernel); it reads every element before it writes it, and each element has one invocation. `setDevice()` then copies nothing. A swap, found by an existing test, keeps both variables apart.
   - **Result** (400 steps, alternating with the version before): `cifar10` 1.2–1.3 → 1.1 ms per step and its plan's memory 35.2 → 15.7 MB; `mnist` 0.67–0.71 → 0.65 and 2.8 → 2.0 MB; the convolutional networks as fast, with 1.5–2.5 MB less; the same results.
   - **Next:** `matmul` that reads a transposed operand as it is (three `transpose` kernels per step of a Dense network); shapes as shader parameters; one kernel for attention; arithmetic in float16; split sums for wide convolutions.
   GPU speed, step 8 (2026-11-29: products that read transposes as they are):
   - **The op:** `matmulTransposed(a, b, axesA, axesB)` (`src/ops/definitions/composite/matmul-transposed.js`), a matmul of transposes of its inputs, of any axes, defined by that decomposition. A rewrite rule (`matmul-transposed` in `src/ops/rewrites.js`) puts it in place of a matmul whose inputs transposes make; it replaces the matmul only, and `rewriteProgram` now drops what nothing uses any more, so a transpose that two products read goes too.
   - **Kernels:** on the GPU the matmul shaders read a transposed operand through `offsetExpression()` with the input's strides in the transpose's order, contiguous along whichever axis has a stride of 1 (`webgpu.matmulTransposed.tiled` and `.split`); on the host, `js.matmulTransposed.rows` makes the transposes as the reference does and multiplies with `js.matmul.rows`'s loop, which is the decomposition bit for bit. The rule needs both, since placement may put work on the host.
   - **Result:** a Dense network's step has three kernels fewer (`mnist`: 24 → 21), attention's products read its heads as they are, and plans hold less memory (`mnist` 2.0 → 1.6 MB, `cifar10` 15.7 → 14.2, `mnist-cnn` 72.4 → 70.8). The time per step changes little (`mnist` 0.65–0.71 → 0.64–0.66 ms, the others within their noise): the copies were small next to the rest of a step at these sizes; they grow with the layers.
   - **Next:** shapes as shader parameters, so that a new batch size does not compile new shaders; one kernel for attention; arithmetic in float16; split sums for wide convolutions.
   GPU speed, step 9 (2026-11-29: kernels that compile side by side):
   - **Measured first:** the first step of a batch size took about as long as compiling its shaders: 180–240 ms for a Dense network, 500–550 ms for the `cifar10-cnn` network, 1.1–1.3 s for a model with attention, against 2–19 ms for a later step. Pipelines are cached per device by source, so training pays this once per batch size (an epoch's last batch, an evaluation of another size), and `predict()` once per number of samples. Compiling a plan's 58 shaders one after another took 540–560 ms, all at once 275–295 ms.
   - **Side by side:** the device's pipelines (`src/backend/webgpu/device/pipelines.js`) compile with `createComputePipelineAsync`: `pipeline(source)` gives a handle at once, and a run of a plan awaits `compiled()` before it dispatches, by when the plan has asked for all its kernels. A source that is not valid WGSL is still reported at the next submit (its module is made in the error scopes); a pipeline that does not compile, when it is dispatched.
   - **Result:** the first step of a batch size: the Dense network 180–240 → 80–100 ms, `cifar10-cnn` 500–550 → 260–285, the attention model 1.1–1.3 s → 250–275 ms; the tutorials on a GPU in 8.5 s instead of 10 (CIFAR-10), 3.1 instead of 4 (MNIST), 6.7 instead of 8 (Shakespeare), with the same results. Later steps as before.
   - **Shapes as shader parameters** would spare a new batch size its compiling (about 0.1–0.3 s now), but every shader builder and the kernels' interface would change, and sizes read at run time make index arithmetic slower: not done; worth it for serving `predict()` at many batch sizes.
   - **Next:** one kernel for attention; arithmetic in float16; split sums for wide convolutions; shapes as shader parameters (above).
   GPU speed, step 10 (2026-11-29: max pooling's gradient in one pass):
   - **Measured first, attention:** in the Shakespeare tutorial's model (context 64, width 64, 4 heads, batch 64), attention takes about a third of a training step (2.6 ms with it, 1.8 ms with a Dense layer in its place). One kernel for it, for training, needs a forward and a backward kernel that computes the weights again (two composite ops, their kernels on both backends, masks and dropout): a large piece of work for perhaps a tenth of a step at this length; it pays more with long contexts, whose weights take memory that grows with the square of their length. Not done yet. Composing a transpose of a transpose into one (so that products read the projections as they are) made the step slower: every product then read through a permutation of four axes, with divisions on every load; reverted.
   - **Measured first, pooling:** max pooling's gradient was three passes over a layer's images: the largest elements marked (written at full size, read twice), their ties counted by `reduceSum`, the share computed; for `cifar10-cnn`'s first layer about 0.3 ms, of which one pass could save about 0.2.
   - **One pass:** `reduceMaxGrad(x, y, g, axes, keepDims)` (`src/ops/definitions/composite/max-grad.js`), a composite op whose decomposition is reduceMax's gradient rule as it was, which the rule now emits. Its kernels: `webgpu.reduceMaxGrad.groups` (float32), an invocation per group that counts the ties and writes each element's share, neighbouring invocations on neighbouring groups; `js.reduceMaxGrad.groups`, the decomposition's arithmetic, bit for bit.
   - **Result:** the pooling and its gradient on `cifar10-cnn`'s first layer 0.59–0.69 → 0.38–0.43 ms; the whole step 2.01–2.04 → 1.84–2.00 ms (600 steps, alternating), with the same results.
   - **Next:** one kernel for attention (see above); arithmetic in float16; split sums for wide convolutions; shapes as shader parameters.
   GPU speed, step 11 (2026-11-29: a wide layer's sums split):
   - **Measured first:** a forward or transposed convolution in one pass sums kernel rows × columns × channels terms per result; in a wide layer with small images (late in a network) that is a long sum over few tiles. [16, 4, 4, 512] to 512 channels: 0.55 ms, a third of what the split product (step 3) took on such a product.
   - **Split:** `conv2d`, `conv2dBias` and `conv2dTranspose` have split kernels too (`webgpu.*.split`), built from the same description of the product as the tiled ones (`conv-tiled.js`: `conv2dProductOf`, `conv2dTransposeProductOf`) and `split-product.js`, preferred by `convSplitPays` under matmul's rule (sums of 512 terms or more, 2^21 multiplications or more, more than one chunk); the transposed convolution of an image of fewer than 8 channels stays direct.
   - **Result** (kernels, 100 runs): [8, 4, 4, 512] to 512: 0.37 → 0.04–0.08 ms; [16, 4, 4, 512] to 512: 0.55 → 0.18; [32, 8, 8, 256] to 256: 0.54–0.61 → 0.46–0.51; `cifar10-cnn`'s third layer 0.10–0.13 → 0.08; large images as before. A network of 64, 128, 256 and 512 filters on 32 × 32 images trains in 4.5 ms per step instead of 5.2 (14%); the benchmarks' narrow networks as before, within their noise.
   - **Next:** one kernel for attention; arithmetic in float16; shapes as shader parameters.
   GPU speed, step 12 (2026-11-30: attention as one op):
   - **Measured first:** in the Shakespeare tutorial's model, attention's core was 11 kernels per layer and 8 transposes, which passed the scores and weights of every head, step and position, [batch, heads, steps, positions], through memory several times: forward and backward 0.28 ms per layer, memory that grows with the square of the length.
   - **One op:** `attention(query, key, value, mask, causal)` (`src/ops/definitions/composite/attention.js`) on the sequences as a Dense projection reshaped gives them, [batch, length, heads, size], so the transposes go too; its decomposition is the computation as it was. Its gradient is one more composite op, `attentionGrad` (`attention-grad.js`), all three gradients in one result that the gradient rule slices: it computes the weights again, and a score's gradient as w (g · v - g · o). On the GPU (`shaders/attention.js`, `attention-grad.js`), after FlashAttention: an invocation per row of a head walks the other sequence in tiles in workgroup memory with an online softmax; the gradient in four passes (each step's statistics into scratch memory, then the query's, key's and value's gradients). On the CPU, a head at a time, bit for bit; one gradient op rather than one per input, because four ops (statistics and three gradients) each computed the weights again: three times slower on a CPU than the decomposition.
   - **Where it pays, measured** (forward and backward per layer, fused against decomposed, causal, 4 heads): heads of 16: 0.19 against 0.26 ms at 64 steps, 0.41 against 0.92 at 256, 1.3 against 3.3 at 1024; heads of 32: even at 64 steps, 0.78 against 1.02 at 256; heads of 64: 0.63 against 0.41 at 64 steps, even at 1024, 7.1 against 7.6 at 2048; heads of 128: 5 times slower (an invocation's registers spill). FlashAttention-2's tiles of queries times keys, which would make wide heads fast, do not fit WebGPU's 16 KB of workgroup memory. So `fusesWell()` makes attention one op for float32 and float64 heads of up to 32 numbers, or up to 64 where steps × positions is at least 2^20; elsewhere `kernelInputs` lowers it and its gradient rule returns null (new: a composite op's rule may decline), which is the computation as it was, forward and backward.
   - **Result:** the Shakespeare tutorial's step 2.70 → 2.57 ms on the GPU (600 steps, alternating), and on the CPU 974 → 937 ms (attention forward and backward 66 → 56 ms per layer). A layer with dropout keeps the decomposition in its training pass (dropout in the kernels: later). Also found: Node 26's `assert.deepEqual` compares typed arrays by their bytes, which tells NaNs apart; the exactness tests compare with `assertSameValues` now.
   - **Next:** dropout inside attention's kernels; one projection for query, key and value; arithmetic in float16; shapes as shader parameters.
   - **On the CPU, later** (2026-12-06, [the CPU attention plan](done/2026-12-06-cpu-attention.md)): the `"js"` kernels compute a head's six products in register blocks (`multiplyBlocks()`), and both CPU backends leave out the terms that are ±0 where that changes no sum (under the causal mask, about half); one layer's attention and its gradient at the `shakespeare` benchmark's shapes 109 → 54 ms on `"js"` (one thread), and a training step 893 → 752 ms, bit for bit as before.
   - **Compile cache:** generated kernels are cached by their source, and prepared plans per batch size, inside the process. Nothing is stored between runs, and the graph hash is not used as a key yet.
   - **Conformance suite as a public tool:** the comparisons exist as tests (`tests/unit/compiler/compiler*.test.js`), not yet as something a plugin author can run on their own kernels.
   - **Fused reductions** (a group that ends in `reduceSum`) are not done; in-place updates are (GPU speed, step 7).
4. **Optimization hooks (done; kernel dtype declarations on every backend, and a fallback to any resource, since 2026-12-08):** composite ops, rewrite rules, fallback policy; storage, compute and accumulation dtypes in kernel declarations, and conversions; scaled quantization (`quantize`, `dequantize`, and the first fused integer op). The narrow dtypes themselves and master weights are already implemented.
   As built (step 1 of 3, 2026-11-28: composite ops and lowering):
   - **Composite ops** have `decompose` in their definition and no reference kernel: the decomposition is the reference, which the interpreter runs (building it for the real shapes), so lowering never changes a result. A kernel for one must give its decomposition's results: bit for bit on `"js"`, where it rounds where the decomposition stores a value and adds in the reference's order; within float32 precision on a GPU.
   - **Lowering** happens while the program is built (pipeline step 5, before fusion): a composite op that the backend cannot run itself is replaced by its decomposition, op by op, through the same simplifications, folding and merging; one whose inputs are constants always is, so that it folds. A backend can run one if it has a kernel for it, or generated code for an element-wise one, where every input has the result's dtype (kernels of composite ops work in one dtype); on a GPU the device's backend must, and the host as well only where the device does not store a value of the op, since placement then puts it on the host; otherwise placement puts the work a device runs on the host only where it is small and the host has a kernel of its own (until 2026-12-16 the host had to be able to always, which made max pooling on a GPU its windows' copies). `compile.kernels` naming a kernel keeps the op.
   - **Gradients**: a composite op's `grad` uses only its inputs and outputs; without one, autodiff differentiates its decomposition, emitted again for the backward pass (so second derivatives work too). `attrs` may now be `number`s (finite).
   - **The ops**: `softmax`, `logSoftmax` and `sigmoid` (builder methods before, made of the same ops), `variance` (two passes), `normalize(x, scale, offset, axes, epsilon)`, the work of batch and layer normalization, and `normalizeGrad`, its gradient with respect to x given the mean and variance. `normalize`'s gradient computes the normalized x again where needed, asking for the statistics as `BatchNormalization` does, so that the compiler merges them with the forward pass's. Kernels: float32 and float64 on `"js"`, float32 on WebGPU (other dtypes are lowered); `sigmoid` in both emitters.
   - **Memory and time**: the extra peak memory of batch normalization went from six copies of its input to one, its own result (a test checks this on the CPU); in the CIFAR-10 tutorial's network on a GPU, from +104 to +26 MB. Its time per step on a GPU went from a few percent to nothing measurable.
   - **GPU kernels with scratch memory**: `create()` may ask for scratch bytes, which the plan allocates. The normalization kernels sum large groups in chunks, a workgroup each, then add up the partial sums; the reductions got the same `split` version, chosen by cost for few results of long sums (a sum per channel of 4.2 million elements, such as the gradient of a bias: about ten times faster).
   As built (step 2 of 3, 2026-11-28: rewrite rules and the fallback policy):
   - **Where rewriting happens.** Not before autodiff, as the [pipeline](#compilation-pipeline) above has it, but on the compiled program of each backend, after autodiff, right after simplification and lowering. Autodiff here runs once, on the device-neutral graph of a model, which is also what a saved model holds; rewriting it would put device-specific choices into saved models. So a rule sees the backward pass too, and a fused op's own `grad` is not used (its decomposition's ops were differentiated). `registerRewrite` is internal until milestone 6; its rules take `(instruction, view)` on the program rather than `(node, graph)`.
   - **The checks** the plan asks for: a rule applies only where the backend can run its replacement (a composite op, so that its decomposition defines what it computes), and never where a value inside the pattern is used outside it. Also not where an op of the pattern has a kernel forced with `compile.kernels`; and a replacement that would not give the pattern's shape and dtype is a bug that stops compiling. `compile.rewrites: false` turns rewriting off.
   - **The first rules** make a Dense or Conv2D layer one op, `dense` or `conv2dBias` (product, bias of one value per unit, relu or not), whose kernels apply the bias and the activation as they store the product. In a training step this needed relu's gradient to use its result rather than its input (equal values, also for -0 and NaN): otherwise the backward pass uses the value before the activation and the pattern cannot be replaced. Measured: the planned peak memory of a training step of the convolutional tutorial networks falls by about 6% (CIFAR-10, batch 128: 98.5 to 91.9 MB); their time per step does not change measurably on a GPU or on the CPU, where it is spent in the convolutions. Training with and without the rules gives the same results, bit for bit on "js".
   - **The fallback policy** follows the declarations: `compile.fallback` is `"error"` by default, which makes an op the backend has no kernel for at all a compile error that names the op and the option; `"resource:<id>"` hands such ops to that resource, which must be a `"js"` resource for now: a GPU backend then runs them on the CPU, as its host work. Work that a GPU backend puts on the CPU by design (dtypes it cannot hold or calculate exactly, small work, `dim`) is not a missing kernel and needs no fallback. No built-in op lacks a kernel on either backend. Since 2026-12-08 (step 5 of [the solid-backends plan](done/2026-12-08-solid-backends.md)) the resource may be of any backend: each op the GPU's backend has no kernel for runs there as a step of its own, values moving through the host, and a model on another instance's resource has that instance fall back to its own CPU.
   As built (step 3 of 3, 2026-11-28: scaled quantization for size; see "As built" in [Scaled quantization](#scaled-quantization)):
   - **The ops:** `quantize` (primitive, element-wise, in both emitters), `dequantize` and `quantizedMatmul` (composite), symmetric with a scale per tensor or per channel. `quantizedMatmul` is the first op calculated in integers: its kernels (`js.quantizedMatmul.rows`, `webgpu.quantizedMatmul.tiled`, which is the tiled matmul on i32 with a rescale as it stores) give its decomposition's results bit for bit on both backends.
   - **Kernels of composite ops may take other dtypes than their result's:** an op declares `kernelInputs(inputDTypes, outputDType)` (integer codes and float scales here); the default is still every input in the result's dtype.
   - **Quantized files:** `export` with `quantize: "int8" | "int4"` saves the matrices as codes and scales and puts a `dequantize` where the saved graph read them. Measured on a small trained network (16 inputs, Dense 64 with relu, layer normalization, Dense 3): its values take 2264 bytes (int8) or 1656 (int4) instead of 5644, the biases and normalization parameters unchanged, and its predictions move by at most 0.008 (int8) or 0.19 (int4).
   - Deferred, as decided with the scope of this step: storage, compute and accumulation dtypes in kernel declarations, and conversions, until a backend needs them; integer kernels that make quantized models faster, with the rewrite rule that uses them; zero points and per-block scales; training through quantization.
5. **Persistence (done):** `export` and `load` in the native format, with op versions; checkpoints; export to other formats. See "As implemented" in [Saving, loading and export](#saving-loading-and-export).
6. **Extension API (done, 2026-12-01):** add `ops.define`, `registerKernel` and `registerRewrite` to the declarations (`src/types/`), document them, and version the backend interface. (Custom dtypes are already public through the `gw.dtypes` classes.)
   Decided first (2026-12-01): ops of one's own may be composite or primitive; kernels of plugins are accepted for every backend there is ("js", "wasm", "webgpu"), each device contract documented as version 1 of the backend interface; rewrite rules go in a new namespace, `gw.compiler`.
   As built:
   - **`gw.ops.define(definition)`** (`src/ops/define.js`) takes the public part of the op registry's definition: name, version, inputs, outputs, attributes, positional arguments, the shape and dtype rules, the gradient rule, and either `decompose` (a composite op, which runs everywhere as its decomposition where no kernel of its own runs it) or `reference` (a primitive op: its kernel in JavaScript, the reference, which becomes its general "js" kernel, `js.<name>.reference`, and so runs on "wasm"; a GPU runs it with a kernel of a plugin, or on the host through `compile.fallback`). The registry's other options (variadic inputs, element-wise and pass-through ops, scalars, `kernelInputs`) stay internal. The name is the op builder's method: an identifier, not a built-in op's, not a property of every object (`constructor`), not the builder's own (`input`, `constant`, `read`, `assign`); an op is defined once in a process. TypeScript code declares an op of its own on `ops.OpBuilder` by module augmentation (checked to work through the package's `exports`). A saved model records the op's name and version; loading one that uses an op the process does not know says to define it first. Export to PyTorch writes a composite op as its decomposition and refuses a primitive one, as for built-in ops.
   - **`gw.backend.registerKernel(kernel)`** (`src/backend/plugins.js`) takes the kernel registry's definition plus `interfaceVersion`, which must be the library's (`gw.backend.interfaceVersion`, `src/backend/interface.js`, which the built-in backends are checked against too): a kernel written for another version is refused, and the error says which versions. The device contracts of version 1 are in the declarations (`backend.KernelInstance`): typed arrays on "js" and "wasm" (and on "wasm" the device's WebAssembly memory, for kernels in WebAssembly), GPUBuffers and `pipeline`, `bindGroup`, `dispatch`, `storageDType` and `target` on "webgpu". Public dtypes are names only; storage, compute and accumulation dtypes stay internal (milestone 4).
   - **`gw.compiler.registerRewrite(rule)`** (`src/compiler/index.js`, a new namespace): the internal registry's rule, with the program view it is matched against declared (instructions with their scopes, values with their kind, shape and dtype, `producer`, `uses`).
   - **A composite op is kept only where a kernel without limits runs it.** Building the example found that the check that keeps a composite op (and lets a rule apply) counted a kernel with `supports`, while the coverage check that follows needs one without: an op whose only kernel had limits was kept, then failed to compile. Every built-in composite op has a general kernel wherever it has one at all, so only plugins could meet it; now such an op is its decomposition, and a kernel with limits runs it where it applies, next to a general one.
   - **Rules in training steps:** a rule cannot replace a pattern whose inner values the backward pass reads (div's gradient reads its divisor), since no value inside a pattern may be used outside it; a pattern whose inner values only feed its next op (a product's, then a sum's, as in `reduceMean(d * d)`) is replaced in training steps too.
   - **Tests and example:** `tests/unit/api/extensions.test.js` uses only the public package: composite and primitive ops in models (bit for bit as the same model written with built-in ops), a "js" kernel that "wasm" runs too, a composite op whose only kernel has limits, a WGSL kernel on a GPU (where there is an adapter), refusals (interface versions, malformed definitions, names), saving, loading and PyTorch export, a saved graph with an unknown op, and a rewrite rule limited to one layer. `examples/getting-started/07-custom-ops.mjs` defines isru (composite) and asinh (primitive, with `Math.asinh`), and, as a plugin would, `meanSquare` with a one-pass kernel and a rule that puts it in place of the `reduceMean(d * d)` of the built-in MeanSquaredError, which trains bit for bit as without the rule.
   - **Not done:** a public conformance check for plugin kernels (milestone 3) and public jobs for the CPU threads. Kernels' storage, compute and accumulation dtypes came on 2026-12-08 (step 2 of [the solid-backends plan](done/2026-12-08-solid-backends.md)): `registerKernel()` takes them, selection takes a kernel only for what it declares, and on the CPU a kernel of float32 runs packed floats cast around (see "Kernel dtypes" in [compiler-and-runtime.md](../architecture/compiler-and-runtime.md)).
7. **Op and layer catalog (done):** convolution, pooling, normalization, dropout (which needs a `random` op built on the counter-based generator), embedding (`gather`), `concat`, `softmax` and the layers built on them; then attention, for sequences. Can run alongside milestones 3–6. Needed for the convolutional benchmark in the GPU plan.
   As built (step 1 of 3, 2026-11-28: classes):
   - **`reduceMax`**, a primitive with a reference kernel and a WebGPU shader. It follows `Math.max`: NaN wins and +0 beats -0, also on the GPU (tested on the bits, as WGSL may assume there is no NaN), and the GPU matches the host bit for bit. The largest of an empty axis is -Infinity, an integer dtype's smallest number, or false. Its gradient goes to the largest elements, shared among ties.
   - **`softmax`, `logSoftmax` and `sigmoid`** are builder methods made of primitives, not ops: with no composite ops yet (milestone 4), they run on every backend and autodiff handles them. Softmax subtracts the largest value (behind `stopGradient`, since the result does not depend on it); sigmoid is written with exp(-|x|), so that neither branch of its `select` can overflow and poison the gradient. The activations `"softmax"` and `"sigmoid"` use them.
   - **Losses and metrics for classes** (see [Losses and metrics](#losses-and-metrics)), and `MeanAbsoluteError`. The tutorials use them instead of writing their own.
   As built (step 2 of 3, 2026-11-28: convolution):
   - **`conv2d`, `conv2dTranspose` and `conv2dKernelGradient`** are primitives, NHWC (see open question 1). The last two are the first one's gradients with respect to its input and its kernel; each of the three is linear in each input and has the other two as its gradients, so no gradient op of a new kind is ever needed. Strides and "valid" or "same" padding (TensorFlow's split); no dilation or groups yet. Each has a reference kernel, a faster `js.*.rows` kernel that adds in the same order (bit-for-bit equal), and a WebGPU shader: a direct convolution, and for the kernel gradient a workgroup per kernel element. They were not hand-tuned at first; see GPU speed in milestone 3 for the tiled products that replaced most of them.
   - **Layers:** `Conv2D`; `MaxPooling2D` and `AveragePooling2D` made of a reshape and a reduction, for windows that do not overlap; `GlobalAveragePooling2D` and `GlobalMaxPooling2D`. Overlapping windows and padding in pooling need ops of their own and come later (they came with step 7 of [the ops and layers plan](done/2026-12-07-ops-and-layers.md): `maxPool` and `avgPool`).
   - The CIFAR loaders give channels-last images.
   As built (step 3 of 3, 2026-11-28: dropout, normalization, embedding, joining):
   - **`randomUniform(step, shape, seed, stream)`**, a primitive: float32 in [0, 1), the top 24 bits of Philox4x32-10 words, a pure function of seed, stream, step and position. Block n is philox([n, 0, step, 0], [seed, hash(stream)]), handed out in the order of `Random`, so at step 0 the numbers are a `Random` stream's. The GPU computes the same integers (the high half of each product from 16-bit halves) and converts them exactly, so its numbers are the host's bit for bit, and `Dropout` drops the same values on every backend.
   - **Where the step comes from.** Layers draw with `context.randomUniform(shape, { seed })`. The model build gives each layer node streams of its own (named as its initializer streams are, plus the order of its draws) and adds a graph input `random:step`, which `Model` feeds with its count of training steps. That count is what a checkpoint saves, so a resumed checkpoint draws what the uninterrupted model would have: the "random-generator counters" of [Saving](#saving-loading-and-export) are this one counter. `evaluate()` and `predict()` draw the numbers of the next training step (no built-in layer draws there).
   - **`gather` and `scatterAdd`**: rows of a table (no batch dimension) by integer indices, and rows added up by index, each the gradient of the other. An index that names no row picks zeros and adds nothing on every backend, since a GPU cannot report it. The GPU's `scatterAdd` has one invocation per result element that looks at every index: exact, but slow for large vocabularies; sorting the indices first would be next.
   - **`concat` and `slice`**, each the gradient of the other, along any axis but the batch. `concat` is the first *variadic* op (`variadic: true` in its definition: one or more inputs, given to the builder as an array). On the GPU it copies each input with a dispatch of its own, so it binds two buffers at a time however many inputs it joins.
   - **Layers:** `Dropout`, `BatchNormalization` (running averages kept as non-trainable variables, updated by the training pass, saved with the weights), `LayerNormalization` (over one axis or several), `Embedding`, `Concatenate`; and the initializers `Ones` and `RandomUniform`. Normalization was made of existing ops, so it kept several values the size of its input for the backward pass: in the network of the CIFAR-10 tutorial (batch 128, on a GPU), batch normalization after each convolution nearly doubled the peak memory of a training step (120 to 224 MB). (A first measurement over 30 steps also showed a fifth more time per step; over 100 steps it was a few percent, the rest warm-up.) Step 1 of milestone 4 gave it kernels of its own.
   As built (step 4, 2026-11-29: sequences):
   - **A batch dimension that `reshape` can merge** (open question 3): a multiple of the batch dimension is one interned symbol (`batchTimes(k)`, `BATCH` for 1), so shape rules still compare dimensions with `===`; `isBatch` and `hasBatch` replace `=== BATCH` wherever any batch dimension is meant. The op builder works out a `-1` in a new shape, as NumPy does; where x has a batch dimension and the new shape names none, the -1 becomes it. Graph inputs, model outputs and a loss's per-sample values keep BATCH itself.
   - **`matmul` in three forms:** two matrices; a matrix applied to the last axis (the leading dimensions of `a` are more rows: a Dense layer on a sequence, and so `Dense` now takes inputs of any rank); and a batch of products with the same leading dimensions (attention, per sample and head). Its gradient never adds up a batch of products afterwards, which would keep a copy of the weights per sample: in the second form, the weight gradient is one product of `a` and the gradient as matrices of all their rows, a reshape that merges the batch dimension (after a transpose, where the batch dimension is not in front). The kernels (reference, `js.matmul.rows` bit for bit, the tiled WGSL kernel with the batch of products as the third dimension of its grid) share one layout, `productLayout()`. The `dense` rewrite rule takes x of any rank, so a Dense layer on a sequence is still one op; `quantizedMatmul` stays a product of two matrices.
   - **Layers:** `MultiHeadAttention` (as Keras's: query, value and key; heads, keyDim, valueDim, outputDim; a causal mask, which replaces a score by -1e9 rather than -Infinity because a GPU may assume that its arithmetic sees no infinities; dropout on the attention weights), `PositionEmbedding` (a trained vector added per position) and `Add` (residual connections). Also the `GlorotUniform` initializer, the default of attention's projections, the `AdamW` optimizer, the element-wise ops `tanh`, `maximum` and `minimum`, and the activations "tanh", "gelu", "silu" and "leakyRelu".
   - **Measured:** a model of an Embedding, a PositionEmbedding, one causal attention block and two Dense layers learns to predict the token two steps back, which only attention can see, to over 95% in 400 steps on the CPU (about 2 s); the same block on Tiny Shakespeare reaches a loss of 2.86 in 38 steps, below the 3.31 of knowing only how common each character is; the tutorial's two blocks (64 numbers per position, 64 characters of context) reach 1.75 on scenes they never read in 16 s on a GPU (three epochs of 40,000 windows), and 2.55 in 160 s on the CPU (two epochs of 2,000). Training with attention is bit for bit the interpreter's on the CPU, and agrees with it within float32 precision on a GPU (tests).
   - **Not yet:** sequences of a length known only when the model runs (shorter ones are padded; see step 5), recurrent layers (since added, in the ops and layers plan below), and faster attention (one kernel for softmax(QK^T)V that keeps no [steps, positions] matrix per head).
   As built (step 5, 2026-11-29: class numbers as targets, and padding):
   - **Targets in the loss's format.** `Loss.targetOf(output)` says what targets a loss takes ({ shape with the batch dimension first, dtype }; by default the output's own), the model makes its target inputs so, and `Metric.targetOf()` must agree (a clear error otherwise). A loaded model keeps its saved targets unless its losses and its metrics are both replaced; a replacement that takes other targets than the kept ones is refused with a message that says which to give too.
   - **`SparseSoftmaxCrossEntropy` and `SparseCategoricalAccuracy`**, with `ignoreClass` for padding: the loss counts those positions as 0 in a sample's mean over all positions (Keras's default; see open question 10), the accuracy does not count them. A class number that names no class is a loss of 0 and never right. For one-hot targets of the same classes both give the dense versions' results bit for bit, which a test checks; so does the Shakespeare tutorial, whose targets became class numbers: the same losses to the digit, with one int32 per position instead of 65 floats.
   - **Padding in attention:** `MultiHeadAttention({ mask: true })` takes a mask as its last input, [batch, positions] or [batch, steps, positions] (bools, or numbers where nonzero means "may look"), combined with the causal mask by `minimum` ("and" of bools) and applied with one `select` into -1e9; `PaddingMask({ padding })` makes one from the tokens. A step that may look at nothing weighs every position alike: finite, never NaN (such steps are padding, which the loss ignores). Exactness tests: what padded positions hold does not change any result, bit for bit.
   As built since ([the ops and layers plan](done/2026-12-07-ops-and-layers.md), 2026-12-07 to 2026-12-08, all 12 of its steps): the catalog grows toward Keras's and PyTorch's, composite ops first. Each step's compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`, the GPUs within float32 precision, and export to PyTorch agrees.
   - **Element-wise ops** (step 1) on every backend: the primitives `pow`, `sin`, `cos`, `erf`, `log1p`, `expm1`, rounding (`round` takes ties to even), a floored `mod`, `equal` and the logical ops, `isNaN` and `isFinite`; composite ops over them (the other comparisons, `clip`, `softplus`, `elu`, `selu`, `mish` and more), and the activations they give ("geluExact" among them).
   - **Picking along an axis** (step 2): the primitives `indexSelect` and `indexAdd`, slices along any axis but the batch by one list of indices for every sample, each the other's gradient, on every backend; and composite ops made of them or of the ops that exist: `flip`, `roll`, `pad` ("constant", "reflect", "replicate", "circular"), `tile`, `repeat`, `stack` and `oneHot`, with `split` a method of the op builder that gives slices.
   - **Reductions, a scan and normal random numbers** (step 3): the primitives `argMax` (the first index of the largest, NaN first) and `cumulativeSum` on every backend; the composite `reduceMin` and `argMin` (of the values in reverse order, exactly for every dtype), `logSumExp`, `reduceAny`, `reduceAll` and `randomNormal` (Box–Muller of two `randomUniform` draws), which layers draw with `context.randomNormal()`.
   - **Convolution attributes** (step 4): `dilations`, `groups` and `pads` ([top, bottom, left, right]) on `conv2d`, `conv2dTranspose`, `conv2dKernelGradient` and `conv2dBias`, in the same op version, on every backend (groups on each backend's direct kernels); `Conv2D` takes `dilationRate` and `groups`.
   - **Convolution layers in 1-D and 2-D** (step 5): `Conv1D` (conv2d on a row; "causal" padding), `Conv1DTranspose` and `Conv2DTranspose` (Keras's sizes, `outputPadding`), `DepthwiseConv1D` and `DepthwiseConv2D` (conv2d with a group per channel) and `SeparableConv1D` and `SeparableConv2D`, which compute what Keras's do given the same weights; the `"js"` kernels (and so `"wasm"`) have loops of their own for more than one group, which made a depthwise convolution at MobileNet's sizes about 25 times faster.
   - **Convolutions of volumes** (step 6): the composite ops `conv3d`, `conv3dTranspose` and `conv3dKernelGradient`, a 2-D op per depth tap of the kernel on the depths it reads, the taps' sums added in order; the `Conv3D` and `Conv3DTranspose` layers, which compute what Keras's do given the same weights; Conv3D in `examples/video/motion/`. Faster than a direct loop on the CPU, so no kernel of their own.
   - **Pooling** (step 7): the composite ops `maxPool` and `avgPool`, windows of slices and reshapes in one to three dimensions, with strides and "valid" or "same" padding (the padding never counted, as in Keras); `MaxPooling1D` to `3D`, `AveragePooling1D` to `3D` and the global ones in 1-D to 3-D with `keepDims`, which compute what Keras's do; windows that tile give the reshape of before, bit for bit; GlobalMaxPooling3D in `examples/video/motion/`. Overlapping windows cost 1.5 to 4.5 times a direct loop on the CPU: a kernel of their own is open.
   - **Resampling** (step 8): the primitive `resample`, one axis scaled up or down with TensorFlow 2's filters and geometry (nearest, linear, Keys's cubic, Lanczos 3 and 5, area; antialiasing; taps outside the input left out), its table of taps built on the host by one function for every backend and the export, and handed to a GPU kernel as a kernel constant, a buffer its plan writes once; its transpose is its gradient. On it the composite `resize` (one to three axes, one after another); `spaceToDepth` and `depthToSpace`; the layers `Resize` (in place of Keras's Resizing and UpSampling1D to 3D), `SpaceToDepth`, `DepthToSpace`, `Cropping1D` to `3D` and `ZeroPadding1D` to `3D`, which compute what Keras's and TensorFlow's do. A 1024 × 1024 RGB image doubles with linear in 94 ms on `"js"` on one thread and 18 on eight.
   - **Layers made of the ops that exist** (step 9): the reshaping, merging, activation, normalization and regularization layers, and `TimeDistributed`, which builds its layer inside its own `build()` (`buildInner()`, which names the layer's variables after the wrapper).
   - **Recurrent layers** (step 10), which step 4 left open: `SimpleRNN`, `LSTM` and `GRU`, unrolled at graph build, `Bidirectional`, and the `Orthogonal` initializer; given the same weights, they compute what PyTorch's do. Their long graphs made autodiff, the rewrite rules and the steps' plans faster (the plan's step 10 has the measurements), and the `many-ops` diagnostic warns above 10,000 ops in a layer.
   - **Attention variants** (step 11): `Attention` ("dot" and "concat" scores), `AdditiveAttention` and `GroupQueryAttention`, which compute what Keras's do given the same weights; GroupQueryAttention shares MultiHeadAttention's parts and the `attention` op.
8. **Several resources (done, 2026-12-01):** data parallelism across local resources, then remote peers ([GPU plan](2026-11-27-desktop-gpu-acceleration.md#phase-4-remote-resource-with-distributed-training), Phase 4). Needs the graph serialization from milestone 3.
   As built (part 1 of 2, 2026-12-01: data parallelism on local resources), as [Multiple resources](#multiple-resources) describes, with these choices:
   - **Two training steps, from one graph:** a model on several resources is built with its training step split (`src/model/build/split.js`): the gradient step, on every resource, fetches the loss sums, each trained variable's gradient (summed over its reads, as before) and the values that the training pass assigns (BatchNormalization's averages), instead of assigning them; the update step, on the primary, takes the averaged gradients and values as graph inputs, clips them (`clipNorm` is global over the averaged gradients) and runs the optimizer, whose state only the primary holds. A model on one resource keeps the fused step, node for node, so nothing changes there.
   - **Averaging on the host:** the shares' gradients and assigned values come back as tensors and are averaged in float64, weighted by the shares' sizes, rounded once; a value that is not a float (a counter) is the primary's. Fetching every gradient and sending the weights back costs a GPU a read and a write of every trained variable per step: cheap enough between local devices, and the place to batch reads or keep a copy on the device later.
   - **Replicas** (`src/model/replica.js`): a resource's device, variable store and compiled steps; the runner holds one per resource. The others hold only what their steps read (the "replicated" variables, but the metrics' accumulators, which they keep per pass), get the primary's values before the first step and after `loadWeights()`, and the changed ones after each update.
   - **Shares** (`src/model/parallel.js`): as equal as can be, the samples left over to the first resources, a share of none left out (a batch smaller than the number of resources). Steps on a GPU are started first, so that they compute while the host runs the CPU's. Each share draws its own random numbers: `random:step` is the step times the number of resources plus the share's index, so shares do not repeat each other's dropout masks, and a checkpoint resumes them exactly.
   - **Evaluation and metrics:** evaluations split their batches the same way; metrics add up every resource's accumulators on the primary, which runs the metrics step. This assumes additive accumulators, which every built-in metric has.
   - **Tests** (`tests/unit/model/parallel.test.js`): a model of Dense layers trains on two and three resources to within 1e-6 of one resource (measured: about 1e-8, the order of additions); with BatchNormalization and Dropout, "js" and "wasm" resources in any mix give the same results bit for bit, a GPU and "wasm" within 1e-4; a split evaluation equals an evaluation on one resource of the same weights, also after `loadWeights()` (and fails if the weights are not given to the others); batches smaller than the number of resources; a checkpoint of a model on two resources resumes on two others exactly; a removed resource stops `fit()` with a `ResourceLostError` that names it; `plan()` and `diagnostics()` per resource; a resource named twice is refused.
   - **Next:** remote peers (part 2), and shares in proportion to each device's speed.

   As built (part 2 of 2, 2026-12-01: remote peers), as [Remote peers](#remote-peers) and Phase 4 of the [GPU plan](2026-11-27-desktop-gpu-acceleration.md#phase-4-remote-resource-with-distributed-training) describe, with these choices:
   - **Channels** (`src/backend/remote/channel.js`, `create-channel.js`): `gw.backend.Channel` sends one message after the other, each after the Promise of the previous `send`; `receive()` takes bytes, an ArrayBuffer, any view, or the fragments of one message (the "ws" package's), and holds what arrives before the library listens. The application's `close` callback is called only when the library ends the channel (something it cannot use arrived, a send failed), not when the application reports with `close()` that its connection ended. `createChannel()` makes one for a WebSocket (binary mode, messages held until it is open), a Worker or a MessagePort, Node's worker_threads included (each message's memory moves to the other side).
   - **Messages** (`messages.js`): a 32-bit little-endian header length, a JSON header, then each tensor's bytes as a saved model holds them; protocol 1. A request has an `id`, its answer the same `re`; an error comes back as one, a `CompileError` with its diagnostics.
   - **Handshake** (`connection.js`, `src/backend/remote/index.js`): the library version, the protocol, the ops (each name with its versions) and the offered resources (id, features, dtypes, threads). `addResource({ backend: "remote", options: { channel, resource } })` fails on another protocol, or on a resource that is not offered, listing those that are; resources of one channel share its connection; `"auto"` never picks `"remote"`. Dtypes are not exchanged: the built-in ones are the same in every instance, packed ones are made from their names, and a codebook's levels travel in the graph.
   - **A replica on the other instance** (`src/model/remote/`): `remote-replica.js` has the methods of a local replica, each a message. When it is made it checks the graph's ops against the handshake's (`model.create()` fails with the list), and sends the graph as a saved model holds it, the steps as positions in it, the compile options (`kernels`, `fusion`, `rewrites`, and `fallback` as true or false, since it names a resource of this instance: the other instance falls back to its own CPU, since 2026-12-08) and the starting values of the variables it holds; the other instance (`peer.js`, `peer-replica.js`) compiles the steps for its own resource and answers with its compiler's notes and the plans, which `create()` and `load()` wait for (`READY`), rejecting with its `CompileError`. A step sends its feeds and gets its fetches, and the plan where the batch size changed; variable stores are numbered, 0 the replica's own, the others a pass's (`withOwn`); setting a variable needs no answer, reading one does. The peer answers messages one at a time, in order. The instance that trains loads the batches and sends each resource its share. Nothing that arrives runs as code: graphs are data, ops are found by name.
   - **Losing a resource** (`src/model/replicas.js`): a channel that closes is a lost device: requests that wait fail, and the model's calls reject with a `ResourceLostError` that names the resource, with the channel's reason. Once the application removes a lost resource other than the primary, the next call that is not made during a pass leaves it out, and the model goes on from the primary's weights of the last step that finished, as [Multiple resources](#multiple-resources) promised (built now, for local resources too). The primary's loss stays final.
   - **Tests** (`tests/unit/backends/remote.test.js`): over a loopback channel, a model trains, evaluates and predicts on another instance's "js" resource exactly as on a local one, and on a local and a remote resource as on two local ones; a second instance in a worker thread (`tests/unit/backends/remote-peer-worker.js`, `createChannel()` on both sides) likewise, and a model there saves and loads; a missing op, a resource that is not offered, another protocol, and a kernel forced by a name the other instance lacks (its `CompileError`) are refused; a worker that ends during `fit()` gives a `ResourceLostError`, after which the model goes on locally, while one whose primary was there stays lost; channels send one message after another, hold messages until a WebSocket opens, and end on bytes that are not a message. `tests/unit/model/parallel.test.js` checks that a model goes on without a removed resource exactly as a checkpoint of it does. In a browser (`tests/browser/pages/remote.js`), a page trains on a Web Worker's resource exactly as on its own. `examples/getting-started/05-distributed/ipc.mjs` trains on a child process's resource, in CI.
   - **Since (2026-12-10):** shares by each device's speed and models cut into sections, with the option `distribution` and memory limits on resources: [the distributed training plan](2026-12-10-distributed-training.md), whose first step made local CPU steps and remote or GPU ones really run at the same time.
   - **Next:** less traffic over a network (compressed updates, synchronizing every few steps), and the plan's other open steps.
9. **Precision optimization (done, 2026-12-01):** designed in its own plan, [2026-12-01-precision-optimization.md](done/2026-12-01-precision-optimization.md); builds on milestone 4. `gw.precision.planOf(model)` and `gw.precision.apply(model, plan)`: a new model whose weights and layer outputs are rounded to the plan's float dtypes, with masters for the weights, and whose ops calculate as before; `gw.precision.suggest()`: the plan whose weights take the fewest bytes in a file within an accuracy goal, from exact measurements on data; and the tutorial `examples/getting-started/08-smaller-models.mjs`. Rounding layer outputs saves no memory yet (a cast after a fused layer is a kernel of its own); that plan's open questions (scaled integers, speed, memory) are later work.

## Prior art

- **TensorFlow.js:** ops are defined once; kernels are registered per backend (`registerKernel`) and gradients per op (`registerGradient`).
- **ONNX:** versioned operator sets keep saved models loadable as operators change.
- **ONNX Runtime:** execution providers claim the subgraphs they can run; everything else falls back to the CPU.
- **PyTorch:** decompositions reduce composite operators to a small core set, which `torch.compile` backends target.

## Open questions

1. **Canonical layout:** decided on 2026-11-28: NHWC, channels last. Images are [batch, height, width, channels] and kernels [height, width, in, out], as in Keras and TensorFlow.js, which is also the layout WebGPU convolution kernels usually prefer. Export to PyTorch transposes the weights once.
2. **Eager mode:** do we offer immediate ops (`gw.ops.add(a, b)` returning a tensor) for preprocessing and debugging? It could reuse the compiler by compiling and caching single-op graphs. If yes, it also needs a `tidy`-style scope helper for its temporary tensors. Without it, custom layers still need a way to look at intermediate values, for example `predict(x, { "fetch": [layer] })`. **Answered on 2026-12-28, by a plan of its own:** [eager ops](done/2026-12-28-eager-ops.md), implemented in `src/ops/eager/`: each op of the builder a Promise of a tensor (`gw.ops.eager`), and functions of the op builder compiled once per signature and run on tensors (`gw.ops.Computation`), both by compiling and keeping small steps as proposed here, without a scope helper (decision 4 of that plan: their results are freed with `using` or `dispose()`, as every tensor is). A Computation takes gradients too, with `ops.gradients(target, sources)` in its `call()` (since 2026-12-29, [their plan](done/2026-12-29-gradients-in-computations.md)). It runs models too, with `ops.predict(model, inputs)` in its `call()`, the models named in its option `models`: their prediction pass a part of its step, their weights read where they are kept, gradients through them (since 2026-12-30, [its plan](done/2026-12-30-models-in-computations.md)). And it trains them, in a training loop of one's own: `ops.predict(model, inputs, { "training": true })` runs a model's training pass, `ops.weights(model)` gives the weights its optimizer trains, `ops.loss()` gives `fit()`'s objective, and `ops.update(model, gradients)` applies the model's own optimizer, its state kept in the model (since 2026-12-30, [its plan](done/2026-12-30-training-loops-over-models.md)).
3. **Dynamic shapes:** decided on 2026-11-29: one symbolic dimension, the batch, is enough for now; sequences have a fixed length per model (shorter ones are padded). What sequence models needed was to calculate with it in one way: `reshape` may merge the batch dimension with the dimensions behind it ([batch, steps, features] into [batch * steps, features]) and split it again, which gives a multiple of the batch dimension, a symbol of its own, saved as `"batch*4"` (graph format 4). The dimensions in front of it keep their number of elements, so each sample stays whole and contiguous, which data parallelism (milestone 8) needs to split a batch. Kernels see concrete shapes, so none had to change; what builds ops on symbolic shapes (shape rules, gradients, lowering) accepts multiples, and only a graph input that is fed must have the batch dimension itself. See milestone 7, step 4.
4. **Fallback default:** decided on 2026-11-28: `"error"`, as the declarations say. A GPU backend's host work by design (dtypes the device cannot hold or calculate exactly, small work) is not a fallback; only an op the backend has no kernel for at all is. See milestone 4.
5. **Autotuning and caches:** is autotuning on by default? Where are its results and the compile cache stored between runs (IndexedDB in browsers, a file in Node), or do they live only in memory at first?
6. **Op version granularity:** per-op versions only, or also one global op set number, as in ONNX?
7. **Type promotion with custom dtypes:** decided for now (see [Data types](#data-types)): two different packed dtypes widen to float32, or to the native integer that holds them, before they are combined. Revisit if a backend gets native kernels for mixed narrow dtypes.
8. **Saving narrow-dtype models:** decided on 2026-11-28: the narrow weights, which are what the model is evaluated with, and the masters only in checkpoints (see "Master weights, as implemented" in [Data types](#data-types)).
9. **Precision defaults:** `compile.precision` sets a model's default float dtype, and a precision plan overrides it per tensor. Should a resource be able to cap precision too, or only report what it supports? This plan assumes it only reports.
10. **Per-sample weights:** should a loader be able to return a `weight` next to `x` and `y`, so that some samples count more in the loss? Padding raises the same question: `SparseSoftmaxCrossEntropy`'s `ignoreClass` counts ignored positions as 0 in a mean over all positions (as Keras does by default), so a sample's mean is diluted by its padding. A mean over the counted positions of the whole batch (PyTorch's `ignore_index`) needs a loss to return a weight per sample (its count of positions) and the model to divide sums by summed weights; with Adam the two train almost alike, and only the logged loss differs much. **Answered on 2026-12-10** ([the training essentials plan](done/2026-12-10-training-essentials.md)): a loader may return a `weight`, for a model with `sampleWeights: true`, and losses divide by the sum of the weights or by the number of samples (`divideBy`). With `classWeights`, ignored positions weigh 0, so weights of 1 give PyTorch's `ignore_index`; without them, the mean is as before.
11. **Scaled quantization details:** decided on 2026-11-28: per tensor and per channel first; symmetric, without zero points; codes rounded half to even and saturated; the integer rescale sums in int32 and rounds after the conversion and after each scale. See "As built" in [Scaled quantization](#scaled-quantization).