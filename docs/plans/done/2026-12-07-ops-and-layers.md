# Plan: The missing ops and layers

**Status:** done (2026-12-07 to 2026-12-08), all 12 steps: the element-wise ops, on every backend; picking along an axis (`indexSelect`, `indexAdd`) and the shape ops made of it; `argMax`, `cumulativeSum`, the reductions made of `reduceMax` and `randomNormal`; dilations, groups and pads in the convolutions; the convolution layers in 1-D and 2-D (transposed, depthwise and separable), with loops of their own for depthwise convolutions on the CPU; the convolutions of volumes and their layers; pooling in 1-D to 3-D with strides and padding, and the global pooling layers; resampling (`resample` on every backend, `resize`, `spaceToDepth`, `depthToSpace`) and the layers Resize, SpaceToDepth, DepthToSpace, Cropping and ZeroPadding; the reshaping, merging, activation, normalization and regularization layers, and TimeDistributed; the recurrent layers and Bidirectional; the attention variants. Each is documented (step 12). The decisions below were built as written, but where a step records a departure; the open questions stay open.
**Date:** 2026-12-07
**Related:** milestones 2 and 7 of [the core plan](../2026-11-27-core-architecture.md#milestones), whose ops and layers this extends, and whose scope already says that recurrent layers are unrolled over sequences of a fixed length; `src/layers/pooling.js`, whose error says that windows that overlap or leave a rest are planned; [resizing in fromPixels()](2026-12-03-resizing-pixels.md), whose geometry `resize` shares.

## Goal

Build the Keras models that GradWeaver cannot build today:

- convolutions in one, two and three dimensions, dilated, grouped, depthwise and separable, and their transposes;
- pooling with any window, stride and padding, in one to three dimensions;
- scaling images down and up (downsampling and upsampling) with the classic filters: nearest, bilinear, bicubic, Lanczos and area, with antialiasing when shrinking;
- the layers Keras has for reshaping, merging, activation, normalization and regularization;
- recurrent layers;
- the element-wise ops, reductions and index ops that these need and that models ask for.

Every new op follows the rules every op follows: it runs on every backend (bit for bit the interpreter's on the CPU, within float32 precision on a GPU), it has a gradient, it is saved and loaded, and it exports to PyTorch.

## What exists

- **53 ops** (`listOps()`, with their kernels from `listKernels()`):
  - 16 element-wise: add, sub, mul, div, greater, maximum, minimum, neg, abs, relu, sqrt, exp, log, tanh, cast, select;
  - three reductions: sum, mean, max;
  - shape ops: reshape, transpose, broadcastTo, concat, slice;
  - matmul, and the conv2d family: conv2d, conv2dTranspose, conv2dKernelGradient;
  - gather and scatterAdd, randomUniform, quantize;
  - composite ops: softmax, logSoftmax, sigmoid, the normalizations, attention, dense, conv2dBias and others.
- **The layers:** Input, Dense, Conv2D, MaxPooling2D, AveragePooling2D, GlobalMaxPooling2D, GlobalAveragePooling2D, BatchNormalization, LayerNormalization, Dropout, Embedding, PositionEmbedding, MultiHeadAttention, PaddingMask, Add, Concatenate, Flatten.
- **The activations by name:** linear, relu, sigmoid, softmax, tanh, gelu (the tanh approximation), silu and leakyRelu.
- **Convolution** is two-dimensional and channels last: images are [batch, height, width, channels], kernels [height, width, in, out]. It takes strides and "valid" or "same" padding; there is no dilation, no groups and no explicit padding. Every backend's kernels take the padding from `convolutionPadding()` (`src/ops/definitions/conv.js`). They skip the taps outside the image rather than adding zeros, since zero times an infinite weight would be NaN.
- **Pooling** reshapes the image so that each window gets axes of its own, then reduces those axes. So it takes only windows that do not overlap, in an image whose size they divide.
- **`gather`** picks rows of a table, a tensor without the batch dimension, such as an Embedding's vectors. No op picks along an axis of an activation.
- **The GPU backends have a kernel for nearly every primitive op**: they lack the structural ones (input, read, reshape and the like), and `"webgl"` lacks randomUniform. They lower composite ops. A new primitive op without a GPU kernel would make a model on a GPU fail to compile (`kernel-missing`), unless `compile.fallback` names a `"js"` resource.

## What is missing

Compared with Keras 3's layers (its API index, read for this plan) and PyTorch's `torch.nn`:

| Family | Missing |
| --- | --- |
| Convolution | Conv1D, Conv3D, Conv1DTranspose, Conv2DTranspose, Conv3DTranspose, DepthwiseConv1D, DepthwiseConv2D, SeparableConv1D, SeparableConv2D; dilation, groups, and explicit or causal padding for all of them |
| Pooling | windows with strides and padding; MaxPooling1D/3D, AveragePooling1D/3D, GlobalMaxPooling1D/3D, GlobalAveragePooling1D/3D; adaptive pooling |
| Resampling | scaling with bilinear, bicubic, Lanczos and area filters, in 1-D to 3-D, up and down, to a size or by a factor (Keras's Resizing scales 2-D images to a size, and its UpSampling1D/2D/3D enlarge by whole factors); space to depth and back (PyTorch's PixelUnshuffle and PixelShuffle); Cropping1D/2D/3D; ZeroPadding1D/2D/3D, and PyTorch's reflection, replication and circular padding |
| Reshaping | Reshape, Permute, RepeatVector |
| Merging | Subtract, Multiply, Average, Maximum, Minimum, Dot |
| Activation | the layers Activation, ReLU, LeakyReLU, PReLU, ELU and Softmax; the activations elu, selu, softplus, softsign, hard sigmoid, hard SiLU, mish and exact GELU |
| Normalization | GroupNormalization, RMSNormalization, UnitNormalization |
| Regularization | SpatialDropout1D/2D/3D, GaussianNoise, GaussianDropout, AlphaDropout |
| Recurrent | SimpleRNN, LSTM, GRU, Bidirectional, TimeDistributed; ConvLSTM1D/2D/3D |
| Attention | Attention, AdditiveAttention, GroupQueryAttention |
| Element-wise ops | pow, sin, cos, floor, ceil, round, trunc, sign, mod, erf, log1p, expm1, equal, less, lessEqual, greaterEqual, notEqual, logical and, or, not and xor, isNaN, isFinite, clip, square, reciprocal, rsqrt |
| Reductions and scans | reduceMin, argMax, argMin, logSumExp, any, all, cumulative sum; reduceProd, cumulative product, topK, sort |
| Shape and index ops | picking along an axis, pad, flip, tile, repeat, stack, split, roll, oneHot |
| Random numbers | normally distributed ones |

**Not in this plan.** Each of these is for a plan of its own:

- optimizers (SGD, RMSprop, learning-rate schedules);
- losses (MAE, Huber, KL divergence);
- initializers other than Orthogonal;
- channels-first layouts (Keras's `data_format`);
- layers that would put code in a file (Lambda; a model file never holds code);
- layers that add losses (ActivityRegularization).

## Design

### Composite first

A new op is a composite op wherever an exact decomposition into existing ops exists. Such an op:

- runs on every backend as soon as it is defined, since each backend lowers it;
- is differentiated through its decomposition by autodiff;
- exports through its decomposition, or as one PyTorch call where `OPS` maps it;
- can get a kernel of its own later, where a measurement shows that it pays. That kernel does its decomposition's arithmetic (bit for bit on the CPU, as attention's kernels do).

The new primitives are only those that no decomposition can make:

| Primitive | Why | Kernels it needs |
| --- | --- | --- |
| the element-wise ops below | functions the current ops cannot make | a reference kernel, and an entry in each emitter's `EXPRESSION` table (js, WGSL, GLSL), which makes them fuse and run on every GPU |
| `indexSelect`, `indexAdd` | picking along any axis of an activation, and its gradient | a reference kernel, and a shader on WebGPU and on WebGL |
| `resample` | scaling along one axis with a filter, in one pass: picking each tap separately would copy the input once per tap (Lanczos takes 6 to 10, more when shrinking with antialiasing) | a reference kernel and a faster `"js"` one, and a shader on each GPU |
| `argMax` | an index, which no reduction gives | a reference kernel and a faster `"js"` one, and a shader on each GPU |
| `cumulativeSum` | a scan | a reference kernel, and a shader on each GPU |

The conv2d family gains attributes rather than new ops ([below](#convolution)).

### Element-wise ops

The primitives:

| Op | Definition | Gradient | On a GPU |
| --- | --- | --- | --- |
| `pow(x, y)` | x^y, with `Math.pow` | y · x^(y−1) for x, 0 where y is 0; log(x) · x^y for y, 0 where x is 0 and y is not negative (as PyTorch masks them) | a GPU's pow is exp2(y · log2(x)), undefined for x < 0: the shaders handle a negative base with an integer exponent, and 0 |
| `sin`, `cos` | `Math.sin`, `Math.cos` (the engine's, as `Math.exp` is) | cos, −sin | GPUs lose accuracy far from 0, so the shaders reduce the argument first |
| `floor`, `ceil`, `round`, `sign` | `round` takes the nearest integer, ties to even, as PyTorch, NumPy and WGSL do. `Math.round` rounds ties up, so the reference rounds itself | 0 | GLSL ES 1.0 has no `round` |
| `mod(x, y)` | floored: the result has the sign of y, as PyTorch's `remainder`, TensorFlow's `floormod` and Python's `%`; not JavaScript's `%` | 1 for x; −floor(x / y) for y | |
| `erf` | JavaScript has no `Math.erf`, so the reference writes out fdlibm's double-precision approximation, which C libraries use | 2/√π · exp(−x²) | the same formula, in float32 |
| `log1p`, `expm1` | `Math.log1p`, `Math.expm1` | 1 / (1 + x); exp(x) | WGSL and GLSL have neither. As built, the shaders use series near 0 (log1p as 2 atanh(x / (2 + x)), expm1 by its Taylor series), not the compensated formulas first proposed (log(u) · x / (u − 1), with u = 1 + x): those need a log accurate relative to its result near 1, and WGSL promises only an absolute 2^−21 there |
| `equal`, `logicalAnd`, `logicalOr`, `logicalNot` | bools | none | |
| `isNaN`, `isFinite` | bools | none | from the bits (a bitcast), since shader compilers may assume there is no NaN |

Composite ops over them:

- `less` is greater with its inputs swapped;
- `lessEqual` and `greaterEqual` are greater or equal, so false for NaN;
- `notEqual`, `logicalXor`, `trunc`, `square`, `reciprocal`, `rsqrt`, `clip`;
- `softplus`, as max(x, 0) + log1p(exp(−|x|)), which does not overflow;
- `softsign`, `elu`, `selu`, `hardSigmoid`, `hardSilu`, `mish`, `logSigmoid`.

The new activation names: "elu", "selu", "softplus", "softsign", "hardSigmoid", "hardSilu", "mish", "exp", and "geluExact" (x Φ(x), with erf; [decision 8](#decisions)).

### Picking along an axis: `indexSelect` and `indexAdd`

**`indexSelect(x, indices, axis)`.** x is any tensor, and `indices` holds 1-D integers. The result is x with `indices.length` slices along `axis`: slice i is slice `indices[i]` of x, or zeros where the index names no slice (as `gather` does). The axis must not be the batch dimension.

**`indexAdd(values, indices, axis, size)`.** The result has `size` slices along the axis. Each is the sum of the slices of `values` whose index names it, added in the order of the indices.

Each op is the other's gradient, so gradients of any order stay between the two (as with gather and scatterAdd).

The indices are a tensor, usually a constant that a composite op makes from shapes. So the GPU kernels read them from a buffer, as `gather`'s do, and a model can also pick with indices it computes.

The composite ops built on them:

- `flip(x, axes)`, and `roll(x, shift, axis)`;
- `pad(x, pads, mode, value)`, with PyTorch's padding modes:
  - "constant": an index of −1 gives zeros, and another value comes through `select`;
  - "reflect", "replicate", "circular";
- the windows of pooling, the depth taps of 3-D convolution, and nearest-neighbour scaling (below).

Slices could make each of these too, but with one slice per index: hundreds of ops for the rows of one image.

### Reductions and scans

- **`argMax(x, axis, keepDims)`** returns int32: the first index of the largest value. NaN counts as the largest (the first NaN wins), as in `reduceMax`. Values compare as numbers, so −0 and +0 tie and the first one wins. It has no gradient. Primitive.
- **`argMin(x)`** is `argMax(neg(x))`, exactly: neg turns the smallest value into the largest, NaN stays NaN, and ties stay ties.
- **`reduceMin(x)`** is `neg(reduceMax(neg(x)))`, which is exact for NaN and for ±0: of +0 and −0, max(−x) is +0, and its negation is −0, the smaller of the two.
- **`logSumExp`, `reduceAny` and `reduceAll`** are composite. `logSumExp` is the largest value plus the log of the sum of exp(x − largest). `reduceAny` and `reduceAll` take bools: a cast, then reduceMax or reduceMin.
- **`cumulativeSum(x, axis, exclusive, reverse)`.** Each element's sum is taken in doubles, in order, and rounded once, as in `reduceSum`. Its gradient is the cumulative sum of the gradient, taken the other way. On a GPU, an invocation walks each row in float32. Primitive.
- **`randomNormal(shape, seed, stream)`** uses Box–Muller on `randomUniform`'s numbers (log, sqrt, cos), so it is repeatable from a seed on every backend. Composite.

Not in this plan: reduceProd, cumulativeProd, topK and sort ([open question 3](#open-questions)).

### Convolution

Each kind, by its Keras name, and what it is made of:

| Layer | Made of |
| --- | --- |
| Conv2D, with `dilationRate` and `groups` | conv2d with the new attributes |
| Conv1D | conv2d on an image of height 1 |
| Conv3D | `conv3d`, a composite op over conv2d |
| DepthwiseConv1D, DepthwiseConv2D | conv2d with as many groups as channels |
| SeparableConv1D, SeparableConv2D | a depthwise conv2d, then a 1 × 1 conv2d (pointwise) |
| Conv1DTranspose, Conv2DTranspose | conv2dTranspose |
| Conv3DTranspose | `conv3dTranspose`, a composite op over conv2dTranspose |

**The conv2d family gets three attributes** ([decision 2](#decisions)), in the same op version. Their defaults keep what a saved graph means: a graph saved before them loads unchanged, since `resolveAttributes()` gives a missing attribute its default.

- **`pads`** is [top, bottom, left, right], or null (the default), in which case `padding` decides as now. Taps in the padding are skipped, as now.
  - It gives Conv1D's "causal" padding (all of it before), PyTorch's numbers, and Conv2DTranspose's `outputPadding`.
  - Every kernel takes its padding from `convolutionPadding()`, so the change is there and in the shape rules.
- **`dilations`** is [down, across], default [1, 1]. Tap (a, b) reads position out · stride − before + a · dilation.
  - This changes the index arithmetic of every kernel, and which taps are inside the image. The kernels: the `"js"` reference, rows, conv-blocks and kernel-gradient kernels; `"wasm"`'s convolution text (or its kernels decline dilation, and leave dilated convolutions to the `"js"` ones); WebGPU's direct, tiled and split shaders; WebGL's.
  - Strides above 1 together with a dilation above 1 are refused, as Keras refuses them.
- **`groups`** defaults to 1. The kernel is [height, width, in / groups, out], out is a multiple of groups, and each result channel sums over its own group's input channels only.
  - The reference kernels and the direct GPU shaders take any number of groups.
  - The blocked, tiled, split and SIMD kernels decline more than one group (`supports()`), until step 5 has measured depthwise convolutions and given them a path of their own where it pays.

PyTorch's conv2d takes all three (asymmetric pads through `F.pad`), so the export stays one call.

**Conv1D** is conv2d on [batch, 1, steps, channels], with its kernel [size, in, out] reshaped to [1, size, in, out]. That is exact, and runs on every backend's tuned kernels. Its padding can also be "causal": (size − 1) · dilation before, none after.

**Depthwise** is conv2d with groups = channels and a kernel [height, width, 1, channels · depthMultiplier]. The layer keeps its variable in Keras's shape, [height, width, channels, depthMultiplier], which holds the same numbers in the same order.

**Separable** is a depthwise convolution, then a pointwise 1 × 1 conv2d, then the bias: a layer, with no op of its own.

**Transposed:** Conv2DTranspose works out the size of its result as Keras does (from the padding, strides, dilation and `outputPadding`), and calls conv2dTranspose with explicit pads. Conv1DTranspose works through an image of height 1.

**3-D: `conv3d` and `conv3dTranspose` are composite ops** ([decision 3](#decisions)). x is [batch, depth, height, width, channels], and the kernel [depth, height, width, in, out]. For each depth tap t, in order:

1. The result depths whose input depth for t is inside the volume form a range.
2. `indexSelect` takes those input depths.
3. A reshape puts them into the batch: [batch · depths, height, width, channels], which the batch dimension allows.
4. conv2d computes them with the tap's slice of the kernel.
5. `indexSelect`, with −1 elsewhere, puts them at their result depths.

The taps' results are added in order. So taps outside the volume are skipped along the depth, as conv2d skips them across, and each tap's sum is rounded before the next one is added: that is the op's definition.

- `conv3dTranspose` is the same steps, transposed (conv2dTranspose, `indexAdd`).
- Strides, padding, dilation and groups along the depth come with it.
- The gradients come through the decomposition. The export is one `F.conv3d`.

**Why not a primitive conv3d:** it would need three new ops (it and its two gradients), with kernels on every backend, for a layer that is used less. The decomposition reuses the tuned 2-D kernels, the GPUs' tiled products among them. It costs one conv2d per depth tap, and a copy of the input's depths per tap. A direct kernel can come later if a measurement asks for it, and would round each depth tap's sum as the decomposition does.

### Pooling

`maxPool(x, window, strides, padding)` and `avgPool(...)` are composite ops for one, two or three spatial axes, on [batch, ..., channels]. Strides default to the window, as in Keras.

- Per spatial axis, `indexSelect` picks each window's positions: out × window indices, reshaped to [out, window]. Then reduceMax or reduceMean reduces the window axes.
- Where windows tile the axis (strides equal to the window, "valid" padding, and a size that they divide), the decomposition is today's reshape, so today's results do not change.
- With "valid" padding and a rest, a slice drops the rest first.
- With "same" padding, a position outside the image never counts:
  - max pooling selects −∞ there;
  - average pooling divides each window's sum by the number of its positions inside the image, as TensorFlow and Keras do (PyTorch's default counts the padding).
- The gradients come through the decomposition: reduceMaxGrad, where ties share, and `indexAdd`.

The layers:

- MaxPooling1D/2D/3D and AveragePooling1D/2D/3D, with `poolSize`, `strides` and `padding`;
- GlobalMaxPooling1D/3D and GlobalAveragePooling1D/3D: reductions, with Keras's `keepDims`.

### Resampling: scaling images down and up

Scaling an image is the classic resampling: each result pixel is a weighted sum of the input pixels near the place it maps to, with the weights given by a filter. Downsampling and upsampling are the same operation with a scale above or below 1, so one op serves both, and the layers are built on it.

**The filters** (the `method`):

| Method | Filter | Taps per axis, without antialiasing |
| --- | --- | ---: |
| "nearest" | the pixel whose centre is nearest, as PyTorch's "nearest-exact" and TensorFlow 2's nearest; a copy, with no arithmetic | 1 |
| "linear" | a triangle: bilinear in 2-D, trilinear in 3-D | 2 |
| "cubic" | Keys's cubic convolution with a = −0.5: bicubic in 2-D | 4 |
| "lanczos3", "lanczos5" | sinc windowed by sinc, over 3 or 5 lobes | 6, 10 |
| "area" | a box: each input pixel weighted by how much of it the result pixel covers | 1 to ⌈scale⌉ + 1 |

The 2-D names "bilinear" and "bicubic" (Keras's and TensorFlow's) are accepted for "linear" and "cubic".

**The geometry** follows TensorFlow 2's `resize`, which is what Keras's Resizing computes ([decision 5](#decisions)):

- **Half-pixel centres.** Result pixel i maps to (i + 0.5) · in / out − 0.5, in input pixels. This is PyTorch's `align_corners=False`, and the geometry of `fromPixels()`'s bilinear scaling, which `core/tensor/resize.js` holds and this extends.
- **`antialias`**, when shrinking, widens the filter by the scale in / out, so that every input pixel counts. PIL always does this, and TensorFlow and PyTorch do it with `antialias=True`. Without it, shrinking by more than the filter's width skips pixels and aliases.
- **At the borders,** nearest, linear and cubic without antialiasing repeat the edge pixel: the index is clamped, as in TensorFlow and PyTorch. Lanczos, area and every antialiased filter use only the taps inside the image, and scale their weights to sum to 1, as TensorFlow's `scale_and_translate` and PIL do. (As built in step 8, every filter does the latter, which is what TensorFlow's cubic does too.)

**`resample(x, axis, size, method, antialias, transposed)`** is a primitive: x scaled along one axis to `size`.

- **Its attributes are the geometry, not tables.** Every kernel builds the taps (their indices and weights) with one shared function, on the host, in doubles, and rounds the weights to the dtype once. So every backend multiplies by the same numbers. A GPU gets the table in a buffer, rather than evaluating sin for Lanczos in float32.
- **Arithmetic.** Each result element is the sum of its taps, weight times pixel, taken in doubles from +0 in tap order and rounded once, like an element of a product. "nearest" copies instead.
- **`transposed` is its gradient.** It uses the same tables inverted: each input position gets the sum of the gradients of the result positions it fed, times their weights, in order. The gradient of the transposed op is the op again, so gradients of any order stay within one op.
- **Locality.** A pixel's NaN or infinity reaches only the results whose taps cover it.
- **Kernels:** the reference kernel; a `"js"` kernel that walks rows, on threads as the reductions do; on WebGPU and WebGL, an invocation per result element that loops over its taps.
- **The export to PyTorch** is a helper that applies the same tables (`index_select`, the weights, a sum). `F.interpolate` alone would compute other numbers for bicubic (PyTorch's uses a = −0.75), and has no Lanczos.

**`resize(x, size, method, antialias)`** is a composite op: `resample` along each spatial axis in turn, for one to three axes, on [batch, ..., channels]. It is separable, as every implementation of these filters is, and the result is rounded to the dtype between the axes.

**The layers:**

- **Resize** is the layer for scaling with these filters, up or down ([decision 11](#decisions)). Its options:
  - either `size`, the result's size per spatial axis, or `scale`, a factor per axis (any positive number; the result's size is floor(size · scale), at least 1);
  - `method`, "linear" by default;
  - `antialias`, default true, which matters only when shrinking.

  It works on 1-D, 2-D and 3-D inputs, according to the input's rank ([batch, steps, channels], [batch, height, width, channels] or [batch, depth, height, width, channels]).

  It takes the place of Keras's Resizing, which scales only 2-D images and only to a size, and of Keras's UpSampling1D/2D/3D, which are Resize by whole factors. With "nearest" and a whole scale, Resize repeats each pixel with a reshape and a broadcastTo instead of `resample`: the same values, exact and cheap. (As built in step 8, it is a `resample` too, which was faster on the CPU.)
- **SpaceToDepth and DepthToSpace** (`blockSize`) use `spaceToDepth` and `depthToSpace`, composite ops made of a reshape and a transpose. SpaceToDepth shrinks while keeping every pixel, and DepthToSpace reverses it. They use TensorFlow's channel order, which fits channels last; PyTorch's `pixel_shuffle` orders an NCHW tensor's channels differently, so the export permutes them.
- **Cropping1D/2D/3D** are slices, and **ZeroPadding1D/2D/3D** use `pad`.

Strided convolutions and pooling shrink images too, with learnt or fixed windows. Blur pooling (a fixed low-pass filter, then a stride) is Resize with antialiasing.

### Other layers

| Layer | Made of |
| --- | --- |
| Reshape, Permute, RepeatVector | reshape, transpose, broadcastTo |
| Subtract, Multiply, Average, Maximum, Minimum, Dot | sub; mul; add and div; maximum; minimum; matmul (Dot's `normalize` divides by the norms) |
| Activation; ReLU (`maxValue`, `negativeSlope`, `threshold`); LeakyReLU, PReLU, ELU, Softmax | activations and element-wise ops. PReLU's slopes are a variable, per channel or shared along `sharedAxes` |
| GroupNormalization | a reshape of the channels into [groups, channels / groups], then `normalize` over the spatial axes and the group's channels |
| RMSNormalization | x · rsqrt(mean(x²) + ε) · scale |
| UnitNormalization | x divided by its L2 norm along the axis |
| SpatialDropout1D/2D/3D | Dropout with one random number per sample and channel, broadcast |
| GaussianNoise, GaussianDropout, AlphaDropout | `randomNormal` (`randomUniform` for AlphaDropout), while training only, as Dropout |
| TimeDistributed | the inner layer on [batch · steps, ...]: a reshape merges the steps into the batch |

TimeDistributed and Bidirectional hold a layer inside a layer. The model file, `model.plan()` and the module names of the PyTorch export must all describe that; step 9 checks what `layer.js` and the file format allow. New layer types and ops change neither `GRAPH_FORMAT` nor `MODEL_FORMAT`: they add to what a file can hold, without changing what existing data means.

### Recurrent layers

SimpleRNN, LSTM and GRU take Keras's options: `units`, `activation`, `recurrentActivation`, `useBias`, `returnSequences`, `returnState`, `goBackwards`, `unitForgetBias`, and for GRU `resetAfter`, which Keras turns on by default. Bidirectional takes `mergeMode`.

They are unrolled when the graph is built, as the core plan's scope says ([decision 9](#decisions)). The number of steps is known then, so each step's cell becomes ops in the graph.

- **The input's share of every gate**, for all steps at once, is one matmul: [batch · steps, in] × [in, gates · units]. Each element sums the same terms in the same order as a step's own product would. Each step then adds the previous state times the recurrent kernel, and applies the gates.
- **Masks:** a PaddingMask's mask keeps the state through masked steps (`select`), as in Keras.
- **Gate order** is Keras's: i, f, c, o for LSTM, and z, r, h for GRU. The tests compare with PyTorch's `nn.LSTM` and `nn.GRU`, whose orders are i, f, g, o and r, z, n, given the same weights.
- **Initial weights:** the recurrent kernels start Orthogonal, Keras's default. That is a new initializer, computed on the host from the seed (QR of normally distributed numbers).
- **Graph size:** the graph grows with the steps, by about fifteen ops a step for an LSTM, which is fine for hundreds of steps. A model of thousands of steps would want a fused op with kernels, as attention has ([open question 4](#open-questions)). Until then, a diagnostic says so.

### Attention variants

- **Attention** (dot-product, Luong's) and **AdditiveAttention** (Bahdanau's) are layers over existing ops.
- **GroupQueryAttention** is MultiHeadAttention whose key and value heads repeat (broadcastTo and reshape) to match the query's heads. That keeps the attention op and its kernels.

## Steps

Steps 1 to 3 are the ops the rest use. Steps 4 to 11 are each a family of layers, and can come in any order after them. Each step lands with its own declarations (`src/types/`), `docs/architecture/api.md`, the website's documentation, its PyTorch export entries, and its tests.

1. **Element-wise ops:** the primitives and composite ops above, with their reference kernels, the three emitters' entries, their gradients and PyTorch's ops (`torch.sin`, `torch.erf`, `torch.remainder` and the rest); the new activation names. Done (2026-12-07): the compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`; rounding, signs, comparisons, the logical ops and the remainder of integers are bit for bit the host's on WebGPU and `"webgl2"` (values only on `"webgl"`, whose `isNaN` and `isFinite` run on the host), and the rest within float32 precision, on SwiftShader; export to PyTorch agrees. The shaders' functions are in `src/backend/{gpu,webgpu/wgsl,webgl/glsl}/math.js`, erf's constants and the reference's rounding and remainder in `src/ops/reference/functions.js`.
2. **Picking and shapes:** `indexSelect` and `indexAdd` on every backend; `flip`, `roll`, `pad`, `tile`, `repeat`, `stack`, `split`, `oneHot`. Done (2026-12-07): the primitives `indexSelect` and `indexAdd` (`src/ops/definitions/pick.js`) have reference kernels and a shader each on WebGPU and WebGL (`shaders/pick.js`); `indexAdd`'s, as `scatterAdd`'s, looks at every index for each result element, so its work grows with the indices times the result. The compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`, the GPUs within float32 precision, and export to PyTorch agrees. Where the build departs from the design above:
    - **`pad`'s "constant" mode joins blocks of the value to x (`concat`)** rather than picking with an index of −1 and putting the value in with `select`: no indices, no mask, and its gradient is `slice`s. The other modes pick with `indexSelect`, and go on mirroring, repeating the edge or wrapping where the border is wider than the axis, as NumPy's `np.pad` does (PyTorch refuses that for "reflect" and "circular"). `pads` is [before, after] for each axis in order, as NumPy takes it, not PyTorch's last axis first; the value is a finite number, as the attribute type `number` allows.
    - **`split` is a method of the op builder** that gives `slice`s: an op has a fixed list of results, and a split's number of parts is an attribute.
    - **`flip` and `roll` have gradient rules of their own**, `flip` and `roll` of the gradient, so that their backward pass does not use `indexAdd`, slow on a GPU. `tile`, `repeat` and `stack` are made of `reshape`, `broadcastTo` and `concat`, not of `indexSelect`, and are differentiated through that.
    - **The decompositions pick with int16 indices** where they fit (`indexConstant()` in `pick.js`): `"webgl"` holds no int32, and an int32 list of indices would leave the op to the host there.
    - **`oneHot`** gives zeros for an index that names no class, as TensorFlow does (PyTorch's refuses it); its dtype is an attribute, float32 by default.
    - **Export:** `indexSelect` is a helper that gives zeros for an index out of range, as `gather`'s does; `flip`, `roll`, `tile`, `repeat` and `stack` are PyTorch's `flip`, `roll`, `repeat`, `repeat_interleave` and `stack`; `pad` and `oneHot` are written as their decompositions; `indexAdd`, as `scatterAdd`, only a training step has.
3. **Reductions, scans and random numbers:** `argMax` on every backend; `argMin`, `reduceMin`, `logSumExp`, `reduceAny`, `reduceAll`; `cumulativeSum` on every backend; `randomNormal`. Done (2026-12-07): the primitives `argMax` (`src/ops/definitions/reduce.js`) and `cumulativeSum` (`scan.js`) have reference kernels and a shader each on WebGPU and WebGL (`shaders/scan.js`); the rest are composite (`composite/reduce.js`, `composite/random.js`). The compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`, the GPUs within float32 precision (indices exactly), and export to PyTorch agrees. On a GPU, `argMax` and the reductions made of `reduceMax` test NaN on the bits, so they agree for NaN and infinities too (where GLSL sees bits); sums and `exp` need not keep them (WGSL may assume there are none), as for `reduceSum`, so the GPU cases give `cumulativeSum` and `logSumExp` finite values. Where the build departs from the design above:
    - **`argMin` and `reduceMin` reverse the order of the values exactly for each dtype**, not by `neg` alone: negating int32's smallest value wraps to itself, and unsigned integers have no negatives. Floats are negated, signed integers subtracted from -1 and unsigned ones from their largest value (neither leaves the range), bools negated with `logicalNot`; a codebook is reversed as float32, since it need not hold its levels negated. The smallest of nothing is the largest value.
    - **`argMax`** takes one axis, the last by default, and `keepDims`; an axis of size 0 gives 0. It has no faster `"js"` kernel: its reference walks each row in place, as one would, and its usual rows (a model's class scores) are too short for threads to pay. Its result is int32, which `"webgl"` does not hold, so it runs on the host there, and so does `argMin`.
    - **`cumulativeSum` on WebGL**: a fragment writes one element, so each element adds up its row up to itself, and the work grows with the square of a row's length. On WebGPU an invocation walks a row. Long sums of saturating integers run on the host, as `reduceSum`'s do.
    - **`logSumExp`** shifts by 0 where the largest value is infinite, as PyTorch does, so that -Infinity - -Infinity makes no NaN; no gradient flows through the shift, so its gradient is softmax. **`reduceAny` and `reduceAll`** take any dtype, a number being true where it is not 0 (NaN too), as PyTorch's do.
    - **`randomNormal`** draws from the streams "<stream>/radius" and "<stream>/angle", and uses `log1p(-u)` rather than `log(1 - u)`: WGSL promises a `log` near 1 only to an absolute 2^-21, so a GPU could give a positive log, and its square root NaN, where step 1's `log1p` keeps the digits. Layers draw with `context.randomNormal(shape, { seed })`; GaussianNoise and GaussianDropout now do, so they draw other numbers than before, of the same distribution.
    - **The interpreter runs a decomposition at the step's batch size**: `randomNormal`'s shape attribute may hold the batch dimension, which no composite op's had, and the interpreter ran decompositions without it (a test in `tests/ops-edge-cases.test.js`).
    - **Export:** `argMax`, `argMin`, `reduceMin`, `logSumExp`, `reduceAny` and `reduceAll` are PyTorch's `argmax`, `argmin`, `amin`, `logsumexp`, `any` and `all`, which give the same indices for NaN and ties; `cumulativeSum` is a helper around `torch.cumsum` (a flip for `reverse`, a shift for `exclusive`); `randomNormal`, as `randomUniform`, only a training step has.
4. **Convolution attributes:** `pads`, `dilations` and `groups` on conv2d, conv2dTranspose and conv2dKernelGradient (shape rules, `convolutionPadding()`, every backend's kernels, the export); Conv2D's `dilationRate` and `groups`. Done (2026-12-07): the three attributes, with defaults that keep what a saved graph means, are `CONVOLUTION_ATTRS` in `src/ops/definitions/conv.js`, which `conv2dBias` takes too, so that the rewrite of a Conv2D layer into one op keeps them; `convolutionAxes()` there gives each kernel its geometry, and `convolutionPadding()` stays where every kernel starts. Conv2D takes `dilationRate` and `groups` (its kernel [height, width, in / groups, filters], as Keras's and PyTorch's). The compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"` (on several threads too), the GPUs within float32 precision (WebGPU on SwiftShader, WebGL in the browsers), and export to PyTorch agrees: still one `F.conv2d` or `F.conv_transpose2d`, with `dilation` and `groups`, after an `F.pad` of the four pads. Where the build departs from the design above:
    - **Strides and dilations above 1 may go together**, as in PyTorch, rather than being refused as Keras refuses them: every kernel's index arithmetic takes both, so refusing would only stop models ported from PyTorch.
    - **Every kernel takes dilations**, the fast ones too: the `"js"` blocks, the `"wasm"` text (two more parameters), WebGPU's tiled and split products and WebGL's packed and blocked kernels. It is index arithmetic in each (tap i is i · dilation rows on), so no kernel declines it.
    - **Groups:** the reference kernels, the direct GPU shaders and WebGL's split kernel gradient take any number; WebGPU's tiled and split products, WebGL's packed and blocked kernels and the `"wasm"` kernels decline more than one (`supports()`). The `"js"` kernels cannot decline them: the compiler keeps the composite `conv2dBias` (the rewrite of a Conv2D layer) only where a backend has a kernel for it that takes every node, one without `supports()` (`keepsComposite()` in `src/core/runtime/executable/sides.js`), so a `"js"` kernel that declined groups would stop that rewrite on `"js"` and `"wasm"` for every convolution. They ran the reference's loop for more than one group instead, which step 5 measured with depthwise convolutions and replaced with loops of their own (`conv-groups.js`).
    - **`pads` are at least 0**, as PyTorch's padding; given, they replace what `padding` gives.
    - **The op builder takes the new attributes after the old ones**, in PyTorch's order: `conv2d(x, kernel, strides, padding, dilations, groups, pads)`, the transpose and the kernel gradient after their `size`, and `conv2dBias` after its `activation`.
5. **Convolution layers in 1-D and 2-D:** Conv1D (with "causal"), Conv1DTranspose, Conv2DTranspose, DepthwiseConv1D, DepthwiseConv2D, SeparableConv1D, SeparableConv2D. Measure depthwise convolutions on each backend at a MobileNet layer's size, and give them a fast path where the direct kernels are too slow. Done (2026-12-07), made of step 4's ops, so no op, file format or export entry changed (`src/layers/conv/`, which Conv2D moved into: `Convolution` in `convolution.js` holds the options and the bias that every one shares, and a 1-D layer is its 2-D self on a row): the compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"` (on several threads too), the GPUs within float32 precision (WebGPU on SwiftShader, WebGL in the browsers, nothing on the host), and export to PyTorch agrees. Given the same weights, the seven layers and Conv2D compute what Keras 3.16's own do, to 1e-4 in float32, over 27 cases of strides, dilations, paddings, `outputPadding`, depth multipliers and groups (`tests/keras-conv.test.js`, which skips where no Python has Keras, as on CI). Where the build departs from the design above:
    - **The depthwise kernel is conv2d's, [size..., 1, channels · depthMultiplier]**, not Keras's [size..., channels, depthMultiplier]: the same numbers in the same order, but in the shape the op takes, HeNormal's fan-in is one channel's taps (Keras's, of that shape, counts every channel's), and quantizing scales each result channel on its own (`quantize.js` scales along a kernel's last axis). A Keras depthwise kernel is reshaped to it on import. A separable layer's variables are `depthwiseKernel`, `pointwiseKernel` [1..., channels · depthMultiplier, filters] and `bias`.
    - **Only Conv1D takes "causal"** (`pads` [0, 0, (size − 1) · dilation, 0] on the row), as in Keras: the depthwise, separable and transposed layers take "valid" and "same". **The transposed, depthwise and separable layers take no `groups`**, as in Keras; Conv1D and Conv2D do.
    - **Strides and dilations above 1 may go together** in every layer, as step 4 allows them in the ops. Keras refuses them; PyTorch does not.
    - **A transposed layer works its sizes out as Keras 3 does** (`transposedAxis()` in `transpose.js`, from JAX's padding of the spread input: "valid" pads span − 1 each side, plus what `outputPadding` or max(span, stride) − span adds after; "same" splits stride + span − 2, or span + span % 2 − 2 + `outputPadding`, with at most span − 1 before), and gives conv2dTranspose the result's size and its `pads`. `outputPadding` must be less than the stride on every axis, as Keras requires.
    - **1-D layers add the bias and apply the activation before the reshape back**, on the 4-D result, so that the rewrite of conv2d, `add` and `relu` into `conv2dBias` still matches them.
    - **Measured** (`tests/bench/kernels/depthwise.mjs`, MobileNet's depthwise layers from 112 × 112 × 32 to 7 × 7 × 1024, 3 × 3, "same", batch 8, against the 1 × 1 convolution after each): step 4's reference loop made a depthwise convolution 4 times slower than the pointwise one after it on `"js"` (179 against 45 ms at 56 × 56 × 128 on 8 threads; 182 against 15 at 112 × 112 × 32), and its transpose and kernel gradient alike. The `"js"` kernels now have loops of their own for more than one group (`src/backend/js/kernels/conv-groups.js`): the taps a result position sees are found once for all its channels, which are the inner loop, and a depthwise convolution of one output a channel sums every channel of a position at once, tap by tap, in a Float64Array (each element's terms in the reference's order, so bit for bit), on the device's threads. At 56 × 56 × 128 on 8 threads: 7.3 ms for the convolution, 7.5 for its transpose and 11.8 for its kernel gradient (179, 222 and 168 before); on one thread 43.5, 40 and 52, against 275 for the pointwise one. `"wasm"` runs the same loops: at 56 × 56 × 128 6.4 ms against 16.5 for its SIMD pointwise one, at 112 × 112 × 32 8.5 against 4.4, the one layer where the depthwise convolution still costs more. The GPUs were not measured here (WSL has no WebGPU adapter): `node tests/bench/kernels/depthwise.mjs --backends webgpu` on a machine with one. Open: a SIMD depthwise kernel on `"wasm"`, and the GPUs' numbers.
6. **3-D:** `conv3d` and `conv3dTranspose`; the Conv3D and Conv3DTranspose layers, measured against a direct loop; Conv3D in an example (`examples/video/motion/`, whose clips are volumes of frames). Done (2026-12-07): the composite ops are in `src/ops/definitions/composite/conv3d.js`, their parts in `conv3d-taps.js`, and the shape rules that they share with the 2-D ops in `conv-shapes.js`; the layers are Conv3D and Conv3DTranspose in `src/layers/conv/` (`static rank = 3`). No backend, file format or kernel changed. The values equal direct loops over the taps exactly, NaN and infinities included where skipped taps and padding must not take them, and in float32 each depth tap's sum is rounded before the next is added, as the definition says (`tests/conv3d.test.js`); the compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"` (on several threads too), the GPUs within float32 precision (WebGPU on SwiftShader, WebGL in the browsers, nothing on the host), and export to PyTorch agrees: one `F.conv3d` or `F.conv_transpose3d` after an `F.pad`, as in 2-D. Given the same weights, the two layers compute what Keras 3.16's do, to 1e-4 in float32, over 8 cases of strides, dilations, groups and `outputPadding` (`tests/keras-conv.test.js`). Where the build departs from the design above:
    - **A third composite op, `conv3dKernelGradient`**, and a grad rule for each of the three, which are each other's gradients as the 2-D ops are, rather than gradients through the decompositions: the backward pass then keeps x, not a copy of its depths for every tap, and gradients of any order are made of the three, which a kernel of their own could replace later.
    - **Depths go back into place with `pad`** (a `concat` of zeros) where they are contiguous, which they always are for conv3d's results: `indexSelect` with −1 elsewhere only places a strided transpose's depths, and picks a strided convolution's input depths; contiguous ones are a `slice`, and a tap that reads every depth takes x as it is. A result depth that no tap reaches is zeros, as an image's pixel is.
    - **No direct kernel**: measured (`tests/bench/kernels/conv3d.mjs`, four layers of video networks, 3 x 3 x 3 kernels, "same", batch 2), the decomposition is faster than a direct loop on the CPU, since it runs on the tuned 2-D kernels and their threads. At 16 x 28 x 28 x 32 to 64 channels: a direct loop in JavaScript (doubles, one thread, every filter of a tap and channel in the inner loop) 1237 ms; conv3d 468 ms on `"js"` and 193 on `"wasm"` on one thread, 70 and 32 on 8. Its time is that of its 2-D work alone (a conv2d per depth tap of every depth, 480 and 196 ms), so picking and placing the depths cost little; they show only where a convolution has little work per element, the first layer of 3 channels: 9.5 ms against 5.8 for the 2-D work on 8 threads of `"wasm"`. The transpose and the kernel gradient take about as long as conv3d. The GPUs were not measured here (WSL has no WebGPU adapter).
    - **No DepthwiseConv3D or SeparableConv3D**, which Keras does not have either; Conv3D takes `groups`, so a depthwise 3-D convolution is a Conv3D with as many groups as channels.
    - **The example** (`examples/video/motion/main.mjs`) trains a network of two Conv3D layers, kernels [2, 3, 3] over pairs of frames, beside the dense ones: 100% of new clips right, where the dense network on the same 4 frames gets 99.6%, with 5,037 weights against 37,253; the whole example trains in 6 s on the CPU.
7. **Pooling:** `maxPool` and `avgPool`; the pooling layers in 1-D, 2-D and 3-D, with strides and padding; the global ones in 1-D and 3-D. Done (2026-12-07): the composite ops are in `src/ops/definitions/composite/pool.js`, their windows in `pool-windows.js`; the layers in `src/layers/pooling/` (`windows.js`: MaxPooling1D to 3D and AveragePooling1D to 3D, `poolSize`, `strides` and `padding`, one op each; `global.js`: GlobalMaxPooling1D to 3D and GlobalAveragePooling1D to 3D, `keepDims`), which MaxPooling2D, AveragePooling2D and the two global 2-D layers moved into with their names. No backend, file format or kernel changed. The values equal direct loops over the windows in float64, NaN and infinities included where the padding, a dropped rest and the positions between windows must not take them, over 10 cases in one to three dimensions; windows that tile give what the reshape and reduction of before gave, bit for bit (`tests/pool.test.js`); the compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"` in six dtypes (on several threads too), the GPUs within float32 precision (WebGPU on SwiftShader, WebGL 2, WebGL 1 and WebGL on bytes in the browsers, nothing on the host), and export to PyTorch agrees, of floats, integers (the padding int32's smallest) and bools (`src/model/pytorch/spatial.js`, where the convolutions moved from `ops.js`: x padded as GradWeaver pads it, `unfold` along each axis, then `amax`, `any`, or the sums divided by those of ones). The layers compute what Keras 3.16's do, to 1e-6, over 18 cases (`tests/keras-pooling.test.js`). Where the build departs from the design above:
    - **Windows of slices and reshapes, not `indexSelect`** ([decision 4](#decisions)): `indexSelect`'s gradient is `indexAdd`, slow on a GPU. Each spatial axis is cut or padded to rows · stride positions and seen as [rows, stride]: position k = q · stride + r of window o is row o + q, column r, so the positions of one q are the first columns of `out` rows from row q, one slice; an axis takes ceil(window / stride) slices, joined in order, and the gradient is their pads, added. Where windows tile, it is the reshape of before (after a slice that drops a rest).
    - **The padding is joined, not `pad`**, whose value must be finite: blocks of the dtype's lowest value for max pooling (`lowestOf()`: −∞, which a float without infinities rounds to its lowest number, −448 in fp8_e4m3; an integer dtype's smallest; false), zeros for average pooling. "same" puts less than half a window before the input, so every window holds a position inside it; the padding is a window's largest only where nothing inside is above it, and then shares the gradient with those ties.
    - **Average pooling with padding calculates in float32** (float64 for float64): the windows' sums, divided by the positions inside, rounded to the result's dtype once more. Summed in a narrow float's own dtype, a window could overflow where its mean does not (three values near 400 in fp8_e4m3, whose largest is 448). Where no window reaches into the padding (always with "valid") it is `reduceMean` of the windows, as the layers were.
    - **A rest is left out, not refused:** with "valid", the layers take any size, as Keras's do; the error of before ("multiples of its window") is gone. A window larger than the input is refused by the layer, by name; with "same" it fits.
    - **The gradients go through the decomposition**, as designed: the backward pass keeps the windows, a copy of x per row offset where they overlap (9/4 of x for 3 × 3 windows 2 apart).
    - **The global 2-D layers take `keepDims` too**, as Keras's do.
    - **Measured** (`tests/bench/kernels/pooling.mjs`, batch 2; a direct loop of max pooling in JavaScript, doubles, one thread): ResNet's first pooling, 112 x 112 x 64, 3 × 3 windows 2 apart, "same": direct loop 11.8 ms; maxPool 29.7 ms on `"js"` and 16.7 on `"wasm"` on one thread, 24.3 and 16.4 on 8; with its gradient 95.3 and 51.0 on one thread. Windows that tile (56 x 56 x 128, 2 × 2): direct loop 3.2 ms, `"js"` 3.2, `"wasm"` 0.2, whose reductions take the windows' axes directly. In 3-D (8 x 28 x 28 x 64, 3 × 3 × 3 windows 2 apart, "same"): direct loop 5.6 ms, 24.7 on `"js"` and 24.0 on `"wasm"`. So overlapping windows cost 1.5 to 4.5 times a direct loop, and 8 threads gain little over one; windows of three axes have three reduced blocks of axes, which the `"wasm"` reductions do not take (they take two), so 3-D pooling runs on the `"js"` kernels even where its windows tile (16 x 56 x 56 x 32, 2 × 2 × 2: 13.7 ms against 0.2 in 2-D). A kernel of pooling's own is [open question 1](#open-questions). The GPUs were not measured here (WSL has no WebGPU adapter).
    - **Not adaptive pooling**, which stays [open question 2](#open-questions).
    - **The example** (`examples/video/motion/main.mjs`): its Conv3D network ends in GlobalMaxPooling3D, the strongest response of each kernel anywhere in the clip, rather than Flatten: still 100% of new clips right, with 2,557 weights rather than 5,037 (fourteen times fewer than the dense network's 37,253); the whole example trains in 5 s on the CPU.
8. **Resampling:** `resample` on every backend, with its shared tables (every filter, antialiasing, the borders, the transpose); `resize`, `spaceToDepth` and `depthToSpace`; the layers Resize, SpaceToDepth, DepthToSpace, Cropping1D/2D/3D and ZeroPadding1D/2D/3D. Measure scaling a 1024 × 1024 image to half its size and to double, with each filter, on each backend. Done (2026-12-08): `resample` is a primitive (`src/ops/definitions/resample.js`, its reference kernel, a `"js"` kernel on threads that `"wasm"` uses too, and kernels on WebGPU, `"webgl2"` and `"webgl"`), its tables built by one function (`resample-taps.js`) that every kernel and the PyTorch export call; `resize`, `spaceToDepth` and `depthToSpace` are composite; the layers are in `src/layers/resizing.js` and `borders.js`. The compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"` for every dtype, the GPUs within float32 precision, the gradients pass a numerical check, the transpose is the adjoint (⟨resample(x), y⟩ = ⟨x, transposed(y)⟩ in float64), the layers compute what Keras's Resizing, UpSampling1D/2D/3D, Cropping and ZeroPadding and TensorFlow's `space_to_depth` and `depth_to_space` do (`tests/keras-resizing.test.js`), and the export to PyTorch agrees. As built, and where it departs from the design:
    - **One border rule for every filter: taps outside the input are left out, and the others' weights scaled to sum to 1.** The design clamped the index for nearest, linear and cubic without antialiasing, but TensorFlow's cubic with half-pixel centres does what the other filters do, and decision 5 follows TensorFlow: an impulse at the edge, doubled, gives 1.0882 first, where clamping would give 1.0703 (`tests/resample.test.js` has TensorFlow's numbers). For linear the two rules give the same values, and nearest never has a tap outside.
    - **The weights are exact, rounded once.** TensorFlow's cubic without antialiasing reads the kernel from a table of 1024 positions, so Keras's Resizing("bicubic", antialias=False) differs from these weights by up to 2e-3; every other case agrees with Keras to 1e-5 (float32), and with TensorFlow's algorithms, written out in float64 in the test, to 1e-12.
    - **`antialias` widens linear, cubic and Lanczos only**; nearest and area ignore it, as in TensorFlow (area already covers every pixel). It defaults to true for the ops too, not only the layer.
    - **Nearest by a whole factor is a `resample` too**, not a repeat (a reshape and a broadcastTo) as the design had it: doubling the 1024 × 1024 image took 28 ms on `"js"` on one thread and 9 on 8, where the repeat took 96 and 93 (broadcastTo runs on one thread), and its gradient 36 ms rather than the repeat's `reduceSum`, 142.
    - **Kernel constants**, new: a GPU gets the table in a buffer of its own. A `KernelInstance` may return `constants` (`[{ values, dtype }]`), which the plan writes once when it is planned, frees with itself and passes to `run()` fourth; a host step gets the arrays. Scratch memory would not do: WebGL shares it among kernels. Optional, so the backend interface version stays. WebGPU and WebGL read each row of the table as (index, weight) pairs in float32, -1 after the last tap; the weights are float32 already for every dtype a GPU computes in.
    - **The `"js"` kernel sums each element on its own**, its taps in order, rather than a row of sums at once: at 3 channels the rows' overhead dominated, and doubling with linear went from 164 to 95 ms on one thread, 34 to 18 on 8. `"wasm"` has no kernel of its own: it runs the `"js"` one, at about the same speed.
    - **Integers on the GPUs:** `resample` is in each GPU backend's `LONG_SUMS` (transposed nearest sums), so saturating packed integers run it on the host, and on `"webgl"`, which calculates integers in float32, so does every integer dtype, nearest's copies too (the dtype rule does not see the method).
    - **The export** writes `resample` as `index_select` and a weighted sum, the indices and weights as buffers of the module (nearest a single `index_select`), and `spaceToDepth` and `depthToSpace` as their decomposition, reshapes and a permute, rather than `pixel_shuffle` and a permutation of its channels.
    - **Tested against TensorFlow rather than PyTorch** (the Testing section planned PyTorch's `interpolate` where it computes the same numbers): TensorFlow is what decision 5 follows, so `tests/resample.test.js` writes out its algorithms in float64 and `tests/keras-resizing.test.js` runs Keras's layers; PyTorch checks the export.
    - **Measured** (`tests/bench/kernels/resample.mjs`: a 1024 × 1024 × 3 float32 image to 512 × 512 with antialiasing and to 2048 × 2048, milliseconds, the median of 5 runs, in WSL on the desktop of the README's numbers). On the CPU:

      | Filter | `"js"`, 1 thread: half, double | `"js"`, 8 threads | `"wasm"`, 1 thread | `"wasm"`, 8 threads |
      | --- | ---: | ---: | ---: | ---: |
      | nearest | 3.5, 28.1 | 3.8, 8.8 | 3.0, 32.5 | 2.5, 6.5 |
      | linear | 15.4, 94.0 | 3.9, 17.8 | 16.9, 111 | 3.0, 16.5 |
      | cubic | 23.8, 134 | 5.6, 24.5 | 25.6, 150 | 4.3, 22.4 |
      | lanczos3 | 34.1, 173 | 6.8, 27.7 | 35.1, 188 | 5.8, 27.3 |
      | lanczos5 | 56.3, 254 | 10.1, 40.9 | 57.2, 266 | 9.4, 44.7 |
      | area | 10.5, 73.8 | 3.3, 15.0 | 12.1, 90.1 | 2.4, 13.3 |

      Without antialiasing, halving takes 0.5 to 0.7 times as long (half the taps). The gradient (the transposed `resample`) of halving takes 1 to 1.5 times halving, that of doubling 0.65 to 0.95 times doubling (nearest's 1.3). Lanczos 5 costs 1.3 ns per tap on one thread; 8 threads are 3 to 6 times faster than one. WSL has no GPU that WebGPU or WebGL reach, so the GPU kernels ran on SwiftShader, Chromium's CPU renderer, in headless Chromium (`--browser --swiftshader`, 3 runs): halving and doubling with linear took 20.7 and 99.2 ms on `"webgl2"`, 14.9 and 80.4 on `"webgl"` and 15.6 and 87.8 on WebGPU, with Lanczos 5 82.0 and 346, 58.4 and 243, 56.5 and 252; nearest doubled in 41 to 50 ms. Those are a CPU's numbers; a GPU's are open.
9. **Other layers:** the reshaping, merging, activation, normalization and regularization layers, and TimeDistributed. Done (2026-12-07), made of the ops that exist, so no backend, file format or export entry changed: the compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`, the GPUs within float32 precision (on `"webgl"` the random numbers are drawn on the host, as Dropout's), and export to PyTorch agrees. GaussianNoise and GaussianDropout draw normal numbers by Box–Muller from two `randomUniform` draws (`src/layers/noise.js`); step 3's `randomNormal` may replace that, which changes the numbers a seed gives. A model file holds the graph, not the layers, so TimeDistributed needed nothing of it: it builds its layer inside its own `build()` (`buildInner()` in `src/layers/layer.js`), which names the layer's variables after it (`<TimeDistributed>/<layer>/kernel`, nested submodules in the PyTorch export), gives the layer back with the model, and freezes it with the wrapper; `model.plan()` lists its ops under the wrapper's name. Bidirectional (step 10) holds its layers the same way.
10. **Recurrent layers:** SimpleRNN, LSTM, GRU, Bidirectional, and the Orthogonal initializer; an LSTM next to the Transformer in `examples/nlp/shakespeare/`. Done (2026-12-07), made of the ops that exist, so no backend, file format or export entry changed (`src/layers/recurrent/`): the compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`, the GPUs within float32 precision (WebGPU on SwiftShader, WebGL in the browsers), and export to PyTorch agrees. Given the same weights, the layers compute what PyTorch's `nn.RNN`, `nn.LSTM` and `nn.GRU` do (GRU with `resetAfter`, the default), one way and both, with padding as PyTorch's packed sequences (`tests/pytorch-recurrent.test.js`), to 1e-5 in float64. Orthogonal is Gram–Schmidt run twice on normal numbers from the seed, which is the Q of the QR. Masks keep the states through a masked step; a layer alone gives the output before it there, as Keras does, and Bidirectional gives zeros, as Keras and PyTorch do. Bidirectional builds its two layers as TimeDistributed builds its one, `buildInner()` taking a `path` (Keras's names, `forward_<layer>` and `backward_<layer>`) and a `stream` of random numbers for each. The graph's size was the cost, as expected, and three parts of the compiler took time with the square of it, measured with an LSTM of 64 units, batch 8, on `"wasm"` with 8 threads, at 1024 steps (about 18 ops a step; a GRU is 23, a SimpleRNN 6):
    - **Autodiff** padded each step's slice gradient to the full input product and summed them: steps² work. The gradients of slices of one value that do not overlap are now joined into one `concat` (`joinableSlices` in `src/core/compiler/autodiff.js`): an LSTM's training step at the example's sizes (64 steps, 128 units, batch 64) went from 615 to 133 ms, its first compile from 1.2 to 0.3 s.
    - **Rewrite rules** rescanned the program after each match. They now take every match in one sweep (`src/core/compiler/rewrite.js`): building the model at 1024 steps went from 20.7 to 3.5 s.
    - **A step's plan** made the shapes of all its values again for each fused group it emitted; the plans now keep one array of shapes, filled as values get theirs (`host-plan.js`, `device-plan.js`): compiling at 1024 steps went from 4.9 to 3.1 s.

    What remains grows faster than the steps: fusion's order (`fusion-order.js`) and the memory blocks (`blocks.js`), where a long program spends most of its compile, and the steps themselves, many small ops. Above 10,000 ops in a layer's inference pass (about 550 steps of an LSTM), the `many-ops` diagnostic warns ([open question 4](#open-questions) is the way past it). The LSTM example (`examples/nlp/shakespeare/lstm.mjs`) trains in about 65 s on the CPU (`"wasm"`, 6000 windows, two epochs) to a validation loss of 1.99 and 41.5% of the characters right; on a GPU it reads more, and that was not measured.
11. **Attention variants:** Attention, AdditiveAttention, GroupQueryAttention. Done (2026-12-07), made of the ops that exist, so no backend, file format or export entry changed (`src/layers/attention/`, which MultiHeadAttention moved into): the compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`, the GPUs within float32 precision (WebGPU on SwiftShader, WebGL in the browsers), and export to PyTorch agrees. Given the same weights, the three compute what Keras 3.16's own layers do, to 1e-4 in float32, with one to three inputs, masks and the causal mask (`tests/keras-attention.test.js`, which skips where no Python has Keras, as on CI). GroupQueryAttention is MultiHeadAttention's parts (`AttentionHeads`, `heads.js`) with fewer key and value heads, each repeated for its query heads in a row (reshape, `broadcastTo`, reshape) before the `attention` op, so it keeps the op's kernels; with as many key and value heads as query heads it is MultiHeadAttention, bit for bit. Attention's "dot" score is the `attention` op with one head, its scale multiplying the queries; "concat" and AdditiveAttention compute their scores in full, [batch, steps, positions, features], whose memory grows with the product of the lengths, as the decomposition of the `attention` op's does: a fused op of their own comes if long sequences need one. A step that may look at no position weighs all alike, as MultiHeadAttention does, where Keras 3.16's Attention gives zeros. Not taken from Keras: Attention's query mask and `return_attention_scores`, and GroupQueryAttention's `sliding_window` and `use_gate`.
12. **Document:** the core plan's milestones and status line; `docs/architecture/core.md` (ops) and `model.md` (layers); the README's tables of what works; `examples/README.md`; this plan marked done. Done for steps 1 to 7, 9, 10 and 11 (2026-12-07): milestone 7 of the core plan has an "As built" entry for them and names step 8 as not yet; `core.md` lists the primitives of steps 1 to 3, the composite ops of steps 2 and 3 and the convolutions' attributes of step 4, the 3-D ops of step 6 and the pooling ops of step 7 (`cpu-backends.md`, `webgpu.md` and `webgl.md` which kernels take groups, `cpu-backends.md` the grouped loops of step 5), `model.md` the layers that hold layers and the long graphs of recurrent ones, `api.md` the convolution and pooling layers, the README the layers there are and those planned. The plan is marked done, and moves to `done/`, once step 8 lands and is documented the same way. Done for step 8 (2026-12-08): milestone 7's "As built" entry has it in place of "not yet"; `core.md` describes `resample` and its tables, and `resize`, `spaceToDepth` and `depthToSpace`; `compiler-and-runtime.md` kernel constants; `cpu-backends.md`, `webgpu.md` and `webgl.md` the kernels of `resample`; `api.md` and the README the layers; the website the layers (its Resizing page, no longer "not implemented yet") and the ops (the Products page, now with resampling); `tests/bench/README.md` the benchmark. No example: the image examples' datasets come in the size their models take, and the live filter scales its frames with `fromPixels()`. The plan is done and in `done/`.

## Testing

- **Every new primitive**, as AGENTS.md asks:
  - its rules in `tests/graph.test.js`;
  - its values in `tests/kernels.test.js`, with NaN, ±0, ±∞ and every dtype it takes;
  - a numerical gradient check in `tests/autodiff.test.js`;
  - its GPU cases in `tests/webgpu-cases/` and `tests/webgl-cases/`, including the arguments where the shaders' functions lose accuracy: large angles, negative bases, ties of round;
  - its PyTorch op.
- **Every composite op** is its decomposition, so the tests check what the decomposition means:
  - against a direct float64 loop written in the test (a dilated, grouped or 3-D convolution, a pooling window, a resampling), within float32 precision, with NaN and infinities placed where padding and skipped taps must not reach them;
  - and compiled steps against the interpreter, bit for bit on the CPU.
- **Resampling** is checked against values worked out by hand: a 2 × 2 image doubled, a 4 × 4 image halved with each filter, and the borders. It is also checked against PyTorch where PyTorch computes the same numbers: nearest-exact, bilinear with and without antialiasing, and bicubic with antialiasing, whose a = −0.5 follows PIL. For Lanczos and area, it is checked against a direct float64 loop in the test. Each table is also checked against its transpose: ⟨resample(x), y⟩ = ⟨x, transposed(y)⟩.
- **Every new layer:**
  - in `tests/layers.test.js`: shapes, options, errors, saving and loading;
  - in `tests/pytorch.test.js`: exported, run in PyTorch and compared with `predict()`. That checks each layer against PyTorch's own convolution, pooling, interpolation and recurrent modules.
- **Training:** a model of each family is trained a few steps on every backend (`tests/compiler-models.test.js` and the GPU cases), bit for bit on 1 and on 3 threads.

## Risks

- **GPU math functions.** WGSL and GLSL leave the accuracy of sin, cos and pow loose. GLSL ES 1.0 (`"webgl"`) has no round and no isnan, and shader compilers may assume there is no NaN. The shaders reduce arguments and test bits, and the GPU cases test where these would fail.
- **Filters differ between libraries.** Bicubic's coefficient (−0.5 or −0.75), the treatment of borders, and when antialiasing applies all vary: TensorFlow, PyTorch, PIL and OpenCV give different pixels near the borders and when shrinking. The plan follows TensorFlow 2, which is what Keras gives, and the tests pin down each choice.
- **erf is ours.** With no `Math.erf`, the reference's approximation defines it. PyTorch's differs in the last bits, as its exp does.
- **Slow decompositions.** Depthwise convolutions in the direct kernels, Conv3D as one conv2d per depth tap, pooling windows and resampling taps as copies of the input, unrolled recurrent layers. Each step measures its layers; a kernel of its own comes where it pays, and does its decomposition's arithmetic.
- **New attributes on conv2d.** An older GradWeaver cannot load a graph that sets them; it names the attribute. That is the usual direction of compatibility.
- **Layers inside layers** (TimeDistributed, Bidirectional) are new to the file format and to the export.
- **Size.** Twelve steps. Steps 4 to 11 are independent once 1 to 3 are done, so their order can follow what is needed first.

## Decisions

Proposed with this draft:

1. **Composite first.** The only new primitives are the element-wise ops listed, `indexSelect` and `indexAdd`, `resample`, `argMax` and `cumulativeSum`. Everything else is a composite op or a layer.
2. **`pads`, `dilations` and `groups` are attributes of the conv2d family**, in the same op version.
3. **Conv1D is conv2d at height 1.** Conv3D and its transpose are composite ops over conv2d, in which each depth tap's sum is rounded before the next is added.
4. **Pooling is a composite op** over windows picked with `indexSelect`, using today's reshape where the windows tile the image. Average pooling with "same" padding divides by the positions inside the image. (As built in step 7, the windows are slices and reshapes, whose gradient is not `indexAdd`.)
5. **Resampling follows TensorFlow 2's `resize`**, which is also what Keras's Resizing computes. That means half-pixel centres; nearest as TensorFlow's (PyTorch's "nearest-exact"); Keys's cubic with a = −0.5 (also PIL's, where PyTorch and OpenCV use −0.75); Lanczos with 3 and 5 lobes; clamped borders without antialiasing, and in-image taps with normalized weights for Lanczos, area and every antialiased filter. One `resample` op scales one axis in one pass, its weights computed once on the host, and images are scaled one axis after another.
6. **Keras's layer names and options**, in camelCase as Conv2D's are now, except for Resize ([decision 11](#decisions)). The new convolution layers' kernels start HeNormal, as Conv2D's do; recurrent kernels start Orthogonal, as Keras's do.
7. **round takes ties to even, and mod is floored**, as in PyTorch, NumPy and TensorFlow.
8. **"gelu" stays the tanh approximation**, as now, and **"geluExact"** is the one with erf. Keras's default is the exact one.
9. **Recurrent layers are unrolled.** A fused op comes only if long sequences need one.
10. **Channels last only:** [batch, steps, channels], [batch, height, width, channels] and [batch, depth, height, width, channels].
11. **Downsampling and upsampling are scaling with these filters, in one layer named Resize**, like the op. It takes a size or a factor, in 1-D to 3-D, and is antialiased by default, since shrinking rarely wants aliasing. It takes the place of Keras's Resizing (2-D, sizes only), of Keras's UpSampling1D/2D/3D (whole factors), and of a separate layer for shrinking: one layer for one operation, with one set of defaults. Blur pooling is Resize with antialiasing, not a layer of its own.

## Open questions

1. **Which fast kernels come first**, once steps 5 to 8 have measured: depthwise convolutions (step 5: the `"js"` kernels' grouped loops; a SIMD one on `"wasm"` is open), a direct conv3d (step 6: not on the CPU, where the decomposition is faster than a direct loop; the GPUs are not measured), pooling windows (step 7: where windows overlap, 1.5 to 4.5 times a direct loop on the CPU, 8 threads gaining little over one; and `"wasm"` reductions of three reduced blocks, for 3-D windows), or resampling.
2. **Adaptive pooling.** Keras 3 has AdaptiveAveragePooling and AdaptiveMaxPooling in 1-D to 3-D, as PyTorch does. Their windows differ from one result position to the next, which `indexSelect` can pick. Should they join step 7?
3. **reduceProd, cumulativeProd, topK, sort, argsort.** Their gradients and GPU kernels (a sort on a GPU) are work of their own. **Answered in part** by step 10 of [porting PyTorch models](2026-12-25-porting-pytorch-models.md#steps) (2026-12-26): `argSort`, `sort`, `argTopK` and `topK` are ops, a bitonic sort on the GPUs and the values' gradient that of `takeAlong`; `reduceProd` and `cumulativeProd` are still open.
4. **A fused recurrent op**, as attention has: for sequences of thousands of steps, and for speed. **Answered** by [recurrent layers as one op](2026-12-23-recurrent-layers-as-one-op.md) (done 2026-12-24): an LSTM's and a GRU's whole sequence as one op on the GPUs.
5. **ConvLSTM1D/2D/3D**: a recurrent cell whose products are convolutions, after steps 5 and 10.
6. **Resize's other options:** cropping or padding to the aspect ratio. Also, `fromPixels()`'s scaling could take the same filters (it has bilinear only), since its geometry is the same.
