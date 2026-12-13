# The public API, as implemented

What each namespace of `gw` holds. The declarations in `src/index.d.ts` and `src/types/` are the specification; this says how they are implemented. Moved from AGENTS.md on 2026-12-01; AGENTS.md has the rules and the map, this the details. The code is the authority where they differ, and the header comment of each file says what it holds.

The namespaces below are the declared API. Within them, only what the stubs listed under [the state of the project](../../AGENTS.md#where-things-stand) cover is missing.

## `backend`

`addResource({id?, backend, device?, options?})` registers a compute resource and resolves to its id; `device` chooses a GPU of `"webgpu"`, `"webgl2"` or `"webgl"` by its index or name in `listDevices(backend)` (`src/backend/devices.js`; the CPU backends ignore it), or is the application's own (`ApplicationDevice`): a `GPUDevice` (`src/backend/webgpu/index.js`, `device/error-scopes.js`), a WebGL context of the backend's version or a canvas (`src/backend/webgl/context.js`, `device/state.js`), which the resource computes on and leaves open, with its backend named (`"auto"` rejects an object); its `options` are per backend (`"js"` and `"wasm"`: `{ threads, workerUrl }`, the second the URL of the library's own file for the threads of an application that is bundled with the library, see [cpu-backends.md](cpu-backends.md); `"webgpu"`: `{ features }`; `"webgl2"` and `"webgl"`: `{ drawBuffers }`, and on `"webgl"` `{ texels }`: `"floats"` or `"bytes"`). `removeResource`, `isAvailable(name)`, `listDevices(name)` (the GPUs a backend can tell apart: `{ index, name, vendor, powerPreference }`), `listResources()` (which shows a CPU resource's `threads`, a GPU resource's `device`).

`registerKernel(kernel)` adds a kernel of a plugin (`src/backend/plugins.js`) for an op on `"js"` (which `"wasm"` runs too), `"wasm"`, `"webgpu"`, `"webgl2"` or `"webgl"`; it declares `interfaceVersion`, which must be `gw.backend.interfaceVersion` (`src/backend/interface.js`, which the built-in backends are checked against too), and the device contracts of that version are documented in `src/types/backend.d.ts` (`KernelInstance`): change them only with the version.

Backend names: `"js"` (CPU, the default for a model that names no resource), `"wasm"` (the CPU in WebAssembly: the heavy kernels in WebAssembly SIMD, the rest on the `"js"` kernels; `"auto"` picks it where there is no GPU), `"webgpu"`, `"webgl2"` (WebGL 2) and `"webgl"` (WebGL 1, for devices without WebGL 2; WebGL 2 calculates in float32, int32, uint32 and bool, WebGL 1 in float32, and both hold the other dtypes widened; `"auto"` passes over them on a software renderer), which exist; planned: `"cuda"`, `"rocm"`, `"oneapi"`, `"directx"`, `"vulkan"` and `"metal"`; `"remote"`, a resource of another GradWeaver instance (see **Remote peers**), which exists; and `"auto"` (the fastest local one available, never `"remote"`). The README's "Backends and platforms" lists each one's state, its speed (★ to ★★★★★: measured for the implemented ones, expected for the planned ones) and the platforms it is for (Vulkan for Android apps and Metal for Apple's, where there is no browser's WebGPU), and must be updated when a backend lands. A named backend is the only one `addResource` asks about: asking a GPU backend loads its runtime. `listResources()` reports a device's own `dtypes`.

`addResource({ memory })` (`src/core/memory-limit.js`) is the most the library allocates on a resource, in bytes or as "8GB": every device asks `requireRoom()` before it allocates, which gives up the longest unused prepared plans first and then throws an `OutOfMemoryError`. `listResources()` tells it, and a `"remote"` resource has that of the resource it stands for. `"webgpu"` takes `options: { api: "opengl" }` in Node (`openGlAdapter()` in `src/backend/webgpu/adapters.js`): Dawn's OpenGL backend, in WebGPU's compatibility mode, for a GPU without a Vulkan driver, as an NVIDIA card in WSL.

`offerResources(channel, {resources})` shares local resources with another GradWeaver instance over a `Channel`: a transport-independent object on which the application sets `send` and optional `close`/`onClose`/`onError` callbacks, and calls `receive(bytes)` and `close()`. `createChannel(socket)` builds one for a WebSocket, Worker or MessagePort. The library does no networking itself.

## `data`

`Tensor(data, shape, {dtype?})` with async `data()` and `dispose()`; `resource`, "host" or the GPU resource that holds it, and `to(resource)`, a copy there (`src/core/tensor/`: the host's storage in `storage.js`, the device's in `device.js`, whose work runs in a turn of the device, `src/core/runtime/turns.js`); `fromPixels()` and `toPixels()`, `fromBuffer()` and `toBuffer()` (`src/core/tensor/exchange.js`; `resize.js`: `fromPixels()`'s `size`, `fit` and `interpolation`, where each target pixel samples the image, bilinear, nearest (whose index is whole-number arithmetic, `nearestIndex()`, so that float32 and float64 cannot round a centre on an edge apart) or area (the covered pixels weighted by the part covered, the shaders looping in the host's order), for the host and the shaders alike; `pixels.js`: what a source or a target is, told apart by what it has, and the host's way through a 2D canvas or an ImageData; on a GPU, its device's `pixels`: `src/backend/webgl/device/pixels.js` with the shaders of `glsl/pixels.js`, `src/backend/webgpu/device/pixels.js` with `shaders/pixels.js`; and its `bufferCopies` for `fromBuffer()` and `toBuffer()`, `buffer-copies.js` of each GPU backend: copies at offsets on WebGPU, the pixel unpack buffer and transform feedback on WebGL 2); `predict()` calls made without waiting for each other overlap on a GPU (`beside` in `src/model/runner.js`), and `predict()` gives its outputs on the primary resource when every input is there (`src/model/places.js`, and the plans that keep their results, `keep`, in `src/core/runtime/executable/`).

`Dataset(loader, options)`, where `loader` is an async function mapping one data definition to one sample `{x, y, weight?}` without a batch dimension (`weight`, a number, for a model with `sampleWeights`; a batch holds them as one float32 tensor on the host); its `cacheMemory`, a size or `{ host, gpu }` (`src/data/memory-size.js`: bytes, or strings such as "32MB", in 1024s), keeps loaded samples (`src/data/cache.js`): on the GPU of a model on one GPU resource first (the runner gives each pass that target, `cacheTarget()` in `src/model/places.js`; the sample's tensors are moved there with `to()`, the bytes reserved before the move since loads run side by side), then on the host, each counted as it really takes (`tensor[BYTES]`, a device's `allocatedBytes()`), and a sample kept on a removed resource is loaded again; a batch whose samples are all on one GPU resource is stacked there by copies on the device (`src/data/stack.js`, `device.copy()` with offsets: on WebGL a draw over the rows that hold the range, `src/backend/webgl/device/copies.js`), and the runner places each batch before its step (`placeBatch()` in `src/model/places.js`: kept on the GPU of a model on one resource, else read back). `.add(...defs)` registers definitions, and `.split(ratio)` moves a share into a new dataset.

`readTensors(source, { names?, format? })` reads the tensors of a file onto the host, `{ tensors, metadata, skipped }` (`src/data/tensor-files.js`): a safetensors file's by key with its `__metadata__`, a PyTorch file's state dict by key (`key` for a checkpoint's; `src/model/torch-file/`), a model file's weights by name (a checkpoint's master where it holds no weight of that name, its optimizer state left out), the format told from the first bytes (`src/model/formats.js`) or named; `readSafetensors()` is `readTensors()` of a safetensors file. `writeTensors(callback, tensors, { format })` (`src/data/write-tensors.js`) writes tensors as a safetensors file or a PyTorch file (`src/model/torch-file/writer.js`), through a callback as `export()` writes. Those `names` picks (a function of the key, or a list of keys that must be there), the others passed over; the header is checked before anything is read, int64 becomes int32 where it fits (`src/model/safetensors/`; see **Importing weights** in [model.md](model.md)).

## `ops`

The op builder (`OpBuilder`), `SymbolicTensor` and `Variable` types that custom layers, losses, metrics and activations are written with; `ops.BATCH` marks the batch dimension. `ops.define(definition)` (`src/ops/define.js`) adds an op of the user's own, the builder's method of its name: composite (`decompose`) or primitive (`reference`, a kernel in JavaScript, which becomes its general `"js"` kernel, `js.<name>.reference`, through `registerReferenceKernel()` in `src/backend/js/kernels/reference.js`), with the public part of the registry's fields; the others (variadic, element-wise, pass-through, scalars, `kernelInputs`) stay internal. An op has one output: several are declared (`outputs`) and held by the graph, but a kernel has one result and a decomposition one value, so `define()` throws `notImplemented()` for them. A name of the builder's own methods is refused, `split` among them, which is no op. TypeScript code declares such an op on `ops.OpBuilder` by module augmentation.

## `compiler`

`registerRewrite(rule)` (`src/compiler/index.js`), the internal rewrite registry's rules, with the program view they are matched against declared in `src/types/compiler.d.ts`.

## `activations`

`define(name, fn)`; layers accept a registered name or a function. Built in: `"linear"`, `"relu"`, `"sigmoid"`, `"softmax"` (along the last axis), `"tanh"`, `"gelu"` (the tanh approximation of GPT-2 and BERT, PyTorch's approximate="tanh"), `"silu"` (x times its sigmoid), `"leakyRelu"` (slope 0.2, as Keras's leaky_relu), `"geluExact"` (with erf, PyTorch's approximate="none"), `"exp"`, and the composite ops of the same names, `"elu"`, `"selu"`, `"softplus"`, `"softsign"`, `"hardSigmoid"`, `"hardSilu"` and `"mish"`. All but linear and relu calculate integer and bool inputs as float32, and keep a float input's dtype (a packed float, which a plain number promotes, is cast back).

## `initializers`

`src/initializers/`: `initializer.js` the base and fixed values, `distributions.js`, `scaling.js`, `matrices.js`.

`Initializer` base class; `Zeros`, `Ones`, `Constant({ value })`; `RandomUniform({ min, max })` (default -0.05 to 0.05, as an `Embedding` starts), `RandomNormal` and `TruncatedNormal({ mean, stddev })` (Keras's 0 and 0.05; the truncated one draws again for a value beyond two deviations, `truncatedNormal()`, so how many numbers it takes from its stream depends on the draws, repeatably); `VarianceScaling({ scale, mode, distribution })` (Keras's: variance scale / n, n the fan in, out or their average by `fansOf()`, Keras's `compute_fans`; a truncated normal widened by 1 / 0.87962566103423978, a normal, or uniform within ±√(3 · scale / n)) and its presets, which extend a hidden base so as not to take its options: `GlorotUniform` (the default of MultiHeadAttention's projections), `GlorotNormal`, `HeNormal` (not truncated, unlike Keras's, so that the starting weights of Dense and the convolutions stay as they were), `HeUniform`, `LecunNormal`, `LecunUniform`; the presets that existed before give their values bit for bit (`(3 · scale) / n` in one division, Glorot's uniform as (2u − 1) · limit; hashes pinned in `tests/unit/layers/initializers.test.js`); `Identity({ gain })` (2-D only, as Keras's); `Orthogonal({ gain })` (Keras's: a matrix of the rows, every dimension but the last, by the columns, the last, with orthonormal columns, or rows where there are fewer rows than columns, made by Gram–Schmidt run twice on numbers from the seed, times `gain`; the default of the recurrent layers' recurrent kernels; a shape of one dimension is refused).

## `regularizers`

`src/regularizers/index.js`: the base class `Regularizer` (`call(weight, ops)` returns a scalar float), `L1({ l1 })` and `L2({ l2 })` (default 0.01) and `L1L2({ l1, l2 })` (default 0), with Keras's formulas, l1 · Σ|w| and l2 · Σw². Every layer option for an initializer has one for a regularizer beside it (`kernelRegularizer` and so on; `tests/unit/training/regularizers.test.js` holds the layers to it), which the layer gives to `addVariable(name, shape, { regularizer })`.

`addVariable()` notes a trained variable with a regularizer in the list of the layer being built (`building.regularized`, which `buildInner()` hands on), and `emitPass()` (`src/model/build/forward.js`) emits the noted terms in the scope of the layer node after its `call()`. The first pass, the training pass, builds the layers, so each variable gets its term once, also where its layer is shared. A term is an extra loss, as `addLoss()` makes one: minimised, not reported, saved with the graph, and handled by replicas and sections as those are. It is of the weight as layers read it, a narrow one rounded, but cast to its master's dtype, where the sums do not overflow. A precision plan rounds the read of a term as any other read, so a weight made narrow by a plan has the same term as one that a layer declared narrow.

## `layers`

### The base class and its conventions

`Layer` base class with `.connect(...sources)` for graph wiring (Keras functional style, not sequential; returns the layer), `.output(index)` and `.share()`. Custom layers override `build` (declare variables with `addVariable`, which also takes a `regularizer`) and `call(inputs, ops, context)`; `context` has `training`, `addLoss(value)`, `randomUniform(shape, { seed })` and `randomNormal(shape, { seed })` (normal numbers, the op `randomNormal`), and in the inference pass of a model that generates `prefill(name, value)`. For generation, a layer is `stepwise` (`static stepwise = true`: its `decode` is its `call`) or overrides `decode(inputs, ops, context)`, one step [batch, 1, ...], whose context adds `position`, `length`, `state(name, shape, dtype)` and `setState(name, value)`; the default `decode` throws an error marked `NOT_STEPWISE` (`layers/options.js`), which `model.create()` reports with the layer's name.

A layer option `axis` counts the batch dimension as axis 0, as in Keras. Images are channels last (NHWC, decided on 2026-11-28): [batch, height, width, channels], and kernels [height, width, in, out] (in / groups for a grouped convolution). Any layer given a `shape` option acts as a model input.

### Core layers

- `Input`, `Flatten`, `Dense` (on the last axis of any rank: [batch, steps, features] gives [batch, steps, units]).

### Convolution (`conv/`)

- `Conv2D` (strides, "valid" or "same" padding, `dilationRate`, and `groups`, which must divide the input's channels and the filters: its kernel is [height, width, in / groups, filters], as Keras's and PyTorch's grouped ones; dilations and strides above 1 may go together, as in PyTorch, which Keras refuses).
- The other convolution layers of steps 5 and 6 (`conv/`, each extending `Convolution` in `convolution.js`, whose `static rank` is 1, 2 or 3; `tests/reference/keras-conv.test.js` compares them and Conv2D with Keras's own, given the same weights, where a Python has Keras):
    - `Conv1D` (a conv2d of an image one row high: a reshape makes the sequence [batch, 1, steps, channels] and its kernel [size, in / groups, filters] one of a row, and the bias and the activation come before the reshape back, so that the rewrite into `conv2dBias` still matches; `padding: "causal"` is `pads` [0, 0, (size − 1) · dilation, 0]).
    - `Conv1DTranspose` and `Conv2DTranspose({ filters, kernelSize, strides, padding, outputPadding, dilationRate })` (`conv2dTranspose` with explicit `pads` and the size of its result as Keras works them out, `transposedAxis()` in `transpose.js`: Keras's padding of the spread input, left and right, gives the result's size and the convolution's padding before, span − 1 − left; `outputPadding` must be less than the stride, as Keras requires; kernel [size..., filters, in]).
    - `DepthwiseConv1D` and `DepthwiseConv2D({ kernelSize, depthMultiplier })` (conv2d with as many groups as channels; the kernel is conv2d's of those groups, [size..., 1, channels · depthMultiplier], which holds Keras's [size..., channels, depthMultiplier] in the same order, so that HeNormal's fan-in is one channel's taps and quantizing scales each result channel on its own) and `SeparableConv1D` and `SeparableConv2D({ filters, depthMultiplier })` (the depthwise conv2d, then a 1 x 1 conv2d with `pointwiseKernel` [1..., channels · depthMultiplier, filters], then the bias; `depthwise.js`).
    - `Conv3D` and `Conv3DTranspose` (`conv3d` and `conv3dTranspose`, composite ops made of a conv2d per depth tap, on volumes [batch, depth, height, width, channels], `requireVolume()` in `spatial.js`; Conv2D's and Conv2DTranspose's options with sizes [depth, height, width], kernels [depth, height, width, in / groups, filters] and [depth, height, width, filters, in]; one frame deep, Conv3D is a Conv2D of each frame, bit for bit).

### Pooling (`pooling/`)

- The pooling layers of step 7 (`pooling/`):
    - `MaxPooling1D`, `2D` and `3D` and `AveragePooling1D`, `2D` and `3D({ poolSize, strides, padding })` (`windows.js`: one `maxPool` or `avgPool` op each, `strides` by default the window, "valid" or "same" padding as Keras's; a window larger than the input with "valid" is refused by the layer, by name; windows that tile give what the reshape and reduction of the layers before gave, bit for bit; `tests/reference/keras-pooling.test.js` compares them with Keras's own, where a Python has Keras).
    - `GlobalMaxPooling1D` to `3D` and `GlobalAveragePooling1D` to `3D({ keepDims })` (`global.js`: `reduceMax` or `reduceMean` over the spatial axes).

### Resizing and borders

- The layers of step 8:
    - `Resize({ size | scale, method, antialias })` (`resizing.js`: one `resize` op on sequences, images or volumes, the rank from the input; `size` one number or one per axis, `scale` a factor whose size rounds down, at least 1; in place of Keras's Resizing, which gives the same numbers, and of UpSampling1D to 3D, which are Resize with "nearest" and a whole `scale`; `tests/reference/keras-resizing.test.js` compares them with Keras's own, where a Python has Keras).
    - `SpaceToDepth` and `DepthToSpace({ blockSize })` (images, TensorFlow's channel order).
    - `Cropping1D` to `3D({ cropping })` (slices) and `ZeroPadding1D` to `3D({ padding })` (`pad`; `borders.js`: one number, one per axis, or [before, after] per axis, and for 1-D [before, after], with Keras's defaults).

### Reshaping

- Made of existing ops (step 9 of the ops-and-layers plan): `Reshape({ targetShape })` (one -1 worked out), `Permute({ dims })` (the batch is axis 0, as in Keras) and `RepeatVector({ n })` (reshape, transpose, broadcastTo; `reshaping.js`).

### Merging (`merging.js`)

- `Concatenate`, `Add` (residual connections).
- Made of existing ops (step 9 of the ops-and-layers plan): `Subtract` (exactly two inputs), `Multiply`, `Average` (a float32 for integers, each cast before the sum, which Keras takes in the integers' dtype, where it wraps), `Maximum`, `Minimum` (two or more, broadcasting as the ops do) and `Dot({ axes, normalize })` (a `matmul` per sample over [batch, rows, size] and [batch, size, columns]; the result has the other axes of the first input, then of the second, [batch, 1] when there are none; `normalize` divides by the length first, at least 1e-7 as Keras's Dot, `toUnitLength` in `normalization/length.js`; `merging.js`).

### Activation layers

- Made of existing ops (step 9 of the ops-and-layers plan): the activation layers `Activation`, `ReLU({ maxValue, negativeSlope, threshold })` (as the relu op, `x < threshold ? below : x`, so NaN stays NaN and a missing slope gives 0, not -0), `LeakyReLU` (Keras's 0.3), `PReLU({ alphaInitializer, sharedAxes })` (relu(x) − alpha · relu(−x), alpha a trained variable with 1 along the shared axes), `ELU` and `Softmax({ axis })` (`activation.js`; integers become float32, a float keeps its dtype).

### Normalization (`normalization/`)

- `BatchNormalization` (batch statistics and running averages in the training pass, the averages otherwise; the averages are non-trainable variables, saved with the weights; frozen, `trainable: false`, it normalizes with the averages in the training pass too and never assigns them, as Keras does; a node made by `share()` of one that trains is refused with a TypeError in `call()`, since each node would assign the averages), `LayerNormalization` (over one axis or several).
- Made of existing ops (step 9 of the ops-and-layers plan): `GroupNormalization({ groups })` (a reshape gives the groups an axis, then `normalize`; gamma and beta per channel), `RMSNormalization` (its variable `scale`) and `UnitNormalization` (x · min(rsqrt(Σx²), 1e12), so zeros stay zeros).

### Dropout and noise

- `Dropout({ rate, seed })` (inverted dropout, active only in the training pass).
- Made of existing ops (step 9 of the ops-and-layers plan): `SpatialDropout1D`/`2D`/`3D` (Dropout with one draw per sample and channel, broadcast), `GaussianNoise({ stddev })`, `GaussianDropout({ rate })` and `AlphaDropout({ rate })` (training only; normal numbers from `context.randomNormal()`, Box–Muller of two `randomUniform` draws; `noise.js`).

### Embeddings

- `Embedding({ inputDim, outputDim })` (a `gather` from its table).
- `PositionEmbedding` (adds a trained vector to each position of a sequence).

### Attention and masks

- `MultiHeadAttention({ heads, keyDim, valueDim?, outputDim?, causal?, dropout? })` (as Keras's: one to three inputs, query, value and key; its kernels are matrices [features, heads * size], so each projection becomes a `dense` op, which a reshape makes [batch, length, heads, size] for the `attention` op (see **Attention**); `causal` replaces a score by -1e9, finite because a GPU may assume that its arithmetic sees no infinities; dropout on the attention weights draws with `context.randomUniform`, through `dropValues` in `dropout.js`; `mask: true` makes the last connected input, after the sequences, a mask: [batch, positions] or [batch, steps, positions], bools or numbers (nonzero: may look), converted exactly by `differsFrom` in `mask.js`, reshaped to [batch, 1, 1 or steps, positions], combined with the causal mask by `minimum` ("and") and applied with one `select` into -1e9; a step that may look at nothing weighs every position alike, finite and never NaN; `build()` checks the mask's shape, and `call()` again for `share()` nodes).
- The attention variants of step 11 (`attention/`, whose `inputs.js` checks the sequences and the mask of all four, as above):
    - `GroupQueryAttention({ headDim, queryHeads, keyValueHeads, causal?, mask?, dropout? })` (Keras's: MultiHeadAttention's parts, `AttentionHeads` in `heads.js`, with key and value projections of `keyValueHeads` heads, each repeated for the `queryHeads / keyValueHeads` query heads it serves in a row, a reshape, `broadcastTo` and reshape before the `attention` op, as Keras's `repeat` along the heads).
    - `Attention({ useScale, scoreMode, causal?, mask?, dropout? })` (Keras's, one head and no projections: `"dot"` is the `attention` op with one head, the trained scalar `scale` multiplying the queries; `"concat"` is concatScoreWeight · Σ tanh(scale · (query + key)) over the features, computed in full, [batch, steps, positions, features]) and `AdditiveAttention({ useScale })` (Keras's, Σ scale · tanh(query + key), `scale` a trained vector [features], GlorotUniform with both fans its length; `scored.js`), which compute their scores in full, hide them as the `attention` op does (`select` into -1e9; a step that may look nowhere weighs all alike, where Keras 3.16's Attention gives zeros), and weigh the values with `softmax` and `matmul`; the sequences are cast to one float dtype, float32's at least with a scale, and the query and key need one number of features.
    - `tests/reference/keras-attention.test.js` compares the three with Keras's layers, given the same weights (where a Python has Keras).
- `PaddingMask({ padding })` (default 0: bools of its input's shape, true where the value differs from `padding`, compared exactly for every dtype; NaN counts as padding).

### Recurrent layers (`recurrent/`)

The recurrent layers (step 10; `recurrent/`): `SimpleRNN`, `LSTM` and `GRU({ units, activation, recurrentActivation, useBias, kernelInitializer, recurrentInitializer, biasInitializer, returnSequences, returnState, goBackwards, mask })`, Keras's layouts and gate orders (an LSTM's input, forget, candidate and output gates, PyTorch's order too; a GRU's update, reset and candidate gates), the variables `kernel` [features, gates · units], `recurrentKernel` [units, gates · units] and `bias`; an LSTM's `unitForgetBias` (default true) starts the forget gate's bias at 1, a GRU's `resetAfter` (default true, Keras's and PyTorch's equations) has a bias [2, 3 · units], an input and a recurrent one.

They are unrolled when the graph is built: one product for the input of every step (a `matmul` and the bias, one `dense` op after the rewrite), then per step a `slice` of it, the product of the state by the recurrent kernel (none at step 0, whose state is zeros) and the gates; an LSTM is about 18 ops a step, a GRU 23, a SimpleRNN 6, so a model of long sequences is large (the `many-ops` diagnostic). Sequences are [batch, steps, features] of a float dtype, with steps known; `returnSequences` gives every step's output, [batch, steps, units], else the last; `returnState` adds the last states (an LSTM's output and cell state), as more results; `goBackwards` reads from the last step and gives the outputs in that order. `mask: true` takes a mask [batch, steps] after the sequence (as MultiHeadAttention's, nonzero: a real step): at a masked step the states stay as they were (`select`), and the output is the one before (zeros before the first real step).

`Bidirectional({ layer, backwardLayer?, mergeMode })` (`bidirectional.js`) runs a recurrent layer forwards and a copy of it that reads backwards (`reversed()`, from the options it was made with), or the `backwardLayer` given (with `goBackwards: true` and the same `returnSequences`, `returnState` and `mask`; the same `units` too where the outputs are joined element by element, `"sum"`, `"mul"` and `"ave"`, a TypeError otherwise), and merges their outputs: `"concat"` (default), `"sum"`, `"mul"`, `"ave"` or `null` (both, as two results); the backward outputs are put back in step order, and a masked step gives zeros, as Keras's and PyTorch's packed sequences do; with `returnState`, the forward states and then the backward ones. It builds both layers with `buildInner()`, whose `path` names them `<Bidirectional>/forward_<layer>/<variable>` and `<Bidirectional>/backward_<layer>/<variable>` (Keras's names), and whose `stream` gives each its own random numbers.

### Layers that hold layers

- Made of existing ops (step 9 of the ops-and-layers plan): `TimeDistributed({ layer })` (`wrappers.js`): the steps join the batch with a reshape (`[-1, ...]`, the batch times the steps), the layer runs on that, and a reshape splits them again; it builds its layer inside its own `build()` with `buildInner()` (`inner.js`), which names the layer's variables `<TimeDistributed>/<layer>/<variable>`, records it among the layers the model has taken (given back with the model), and makes the layer's `trainable` follow the wrapper's; it refuses a layer that is connected, an input, a `share()` node or already in a model, and one of several results.

## `losses` and `metrics`

`Loss` / `Metric` base classes (custom ones are written in ops). The built-in losses and metrics calculate in floats (an output of integers or bools is cast first: to float32, in `PSNR` to float64), and a NaN score is never a right answer.

### Losses

- `MeanSquaredError`, and Keras's other regression losses (`src/losses/regression.js`): `MeanAbsoluteError` (a class of its own beside the metric of the name; `src/index.js` imports it as `MeanAbsoluteErrorLoss`), `Huber({ delta })`, `LogCosh` (x + softplus(−2x) − log 2), `MeanSquaredLogarithmicError` (with `log1p`), `MeanAbsolutePercentageError`, `CosineSimilarity({ axis })` (each norm at least 1e-7, as Keras 3's `normalize()`; `axis` counts the batch dimension as 0 and may not be it) and `Poisson` (of log rates: exp(s) − y·s).
- `SoftmaxCrossEntropy`, `SparseSoftmaxCrossEntropy({ ignoreClass })` (class numbers as targets) and `BinaryCrossEntropy`, each with Keras's `labelSmoothing` (default 0, which emits no op: the graph of a loss without it; the sparse one smooths without one-hot targets, 1 − α times the named class's term and α times the mean of every class's, so a class number that names no class gives only that share), and `KLDivergence` (Σ y (log y − logSoftmax(s)), a term of a target of 0 or below 0, with no log of 0 taken; `src/losses/cross-entropy.js`).
- The focal cross-entropies (`src/losses/focal.js`): `BinaryFocalCrossEntropy({ gamma, alpha, applyClassBalancing, labelSmoothing })` (the binary cross-entropy times (1 − pt)^γ, 1 − pt = y·sigmoid(−s) + (1 − y)·sigmoid(s)), `SoftmaxFocalCrossEntropy({ gamma, alpha, labelSmoothing })` and `SparseSoftmaxFocalCrossEntropy({ gamma, alpha, ignoreClass })` (−α (1 − p)^γ log p from log-softmax, 1 − p as −expm1(log p); the sparse one bit for bit the other's of one-hot targets; for 0 < γ < 1 the power is taken of 1 where its base is 0 and set to 0, so that a sure answer's gradient is 0, not 0 · ∞).
- The hinges (`src/losses/hinge.js`): `Hinge`, `SquaredHinge` (a target of 0 counts as −1, each on its own) and `CategoricalHinge`.
- The losses of overlap (`src/losses/segmentation.js`): `Dice` and `Tversky({ alpha, beta })`, over each sample's positions (Keras's default takes the batch).

Every loss gives one value per sample, the mean over its positions (Dice's and Tversky's sums); the cross-entropies, KL divergence and the focal losses take scores (no activation on the last layer: softmax or the sigmoid is part of the loss), calculated so that nothing overflows.

### Weights in losses

- **Of classes** (`src/losses/weights.js`): `classWeights` on the softmax cross-entropies and their focal forms, `positiveWeight` on the binary ones. `call()` multiplies each position's loss by the weight of its true class. A class number that names no class weighs 0, and so does `ignoreClass`.
- **Of samples:** with `model.create({ sampleWeights: true })` the graph has the input `sampleWeight`, float32 [batch], by which `emitLosses()` multiplies every loss. The runner feeds 1s where the loader gave no weights, and refuses weights that the model would ignore (`weighBatch()` in `src/model/feeds.js`).
- **The divisor** is each loss's `divideBy`: `"weights"` (the default, PyTorch's) or `"samples"` (Keras's). With `"weights"`, a loss has a `weight` per sample beside its values (`Loss.weightOf(yTrue, ops)` times the sample's weight), which depends on the targets alone and so is the same for every pass. The objective is the mean loss over the mean weight; steps also fetch the sum of the weights, so that the reported losses divide by it over the whole pass (`meanLosses()`).
- Without weights nothing is emitted: graphs and files are what they were.

### Metrics

Metrics: `PSNR`, `CategoricalAccuracy` (the highest score is the true class's, the class with the largest target; ties count as right), `SparseCategoricalAccuracy({ ignoreClass })`, `BinaryAccuracy({ threshold })` (default 0, for scores), `MeanAbsoluteError`; they sum each batch on the device and add the sums to float64 accumulators. `build(outputShape)` declares the accumulators, knowing the output's shape without the batch dimension. On several resources they are added up, so every metric is a function of sums.

- `Precision`, `Recall`, `F1` and `MeanIoU` follow from three counts per class (`ClassCounts` in `src/metrics/class-counts.js`): how often it was predicted, how often it was true, and both; no confusion matrix is kept. `kind` says what the targets are: `"binary"` (the default, with `threshold`; counted as two classes), `"categorical"` or `"sparse"` (with `ignoreClass`). The first three give the value of "yes", of one class (`classId`) or an `average` (`"macro"`, the default, `"micro"`, `"weighted"`). A batch is counted in int32 with `scatterAdd`. A division by 0 gives 0, and `MeanIoU` leaves out classes neither predicted nor there, as Keras. The predicted class is the first of those that tie, where the accuracies count every tie as right.
- `AUC({ curve, thresholds, fromScores })` counts the positions of each kind between evenly spaced thresholds, and sums the area from these counts with Keras's formulas (trapezoids for `"roc"`, Davis and Goadrich's interpolation for `"pr"`).
- `TopKCategoricalAccuracy({ k })` and `SparseTopKCategoricalAccuracy({ k, ignoreClass })` sort nothing: the true class is among the `k` best where fewer than `k` scores are higher than its own.
- A NaN among a position's scores is never right: it predicts no class, and for `AUC` it is a "yes" in the lowest bucket or a "no" in the highest.

### Targets and classes

`losses[i]` pairs with `outputs[i]`. A loss says what targets it takes with `targetOf(output)` (by default the output's own shape and dtype; the sparse ones: [batch, ...] int32 class numbers), the model makes its target inputs so (`targetFormats` in `src/model/build/losses-metrics.js`), and an output's metrics must take the same (`Metric.targetOf`). The sparse ones match classes by exact integer comparison (`src/losses/classes.js`: `greater` and `maximum`, no float rounding, no classes × classes table); `ignoreClass` positions count as 0 in the loss's mean over all positions and are not counted by the accuracy; a class number that names no class is a loss of 0 and never right. A loaded model keeps its saved targets unless its losses and metrics are both replaced (`rebuildModel`).

### Options of the built-in classes

Every built-in class of these namespaces, and of `layers`, `optimizers` and `initializers`, refuses an option it does not have (`requireClassOptions()` in `src/core/options.js`, by the `static options` and `static className` each declares; a class of the user's own is not checked). A built-in layer checks what it shares with others through `src/layers/options.js` (`requireBoolean()`, `requireCount()`, `requirePositive()`, `requireNotNegative()`, `requireInteger()`): a true-or-false option takes only `true` or `false` (a TypeError for `"false"` or 0, which were once taken for a truth value), `share()` takes only `name`, and `Resize` checks what its `size` and `scale` are where it is created (that there is one per axis, when its input is known).

## `optimizers`

### The optimizers

- `Optimizer` base class.
- `SGD` (`momentum`, `nesterov`; learning rate 0.01 by default, `static defaultLearningRate`), `RMSprop` (`rho`, `momentum`, `epsilon`, `centered`) and `Adagrad` (`initialAccumulatorValue`, `epsilon`: its slot `a` starts there, from an initializer of the slot rather than an array), Keras's rules and defaults, each slot made only where its option asks (no velocity without momentum).
- `Adadelta` (`rho`, `epsilon`), `Adamax` and `Nadam` (`beta1`, `beta2`, `epsilon`) and `Lion` (`beta1`, `beta2`), Keras's too: Adamax and Nadam count updates in `optimizer/step` as Adam does, and Nadam keeps the product of its momenta in a float64 variable of one value, `optimizer/momentumProduct` (starting at 1 through the initializer `Constant`; a GPU leaves it to the host with the step's other float64 scalars).
- `Adam` (with `amsgrad`: the largest second average so far, in the slot `vhat`, takes the average's place).
- `AdamW` (Adam whose `weightDecay` defaults to 0.004: `static defaultWeightDecay`, which the base reads; it keeps Adam's state variables, and is saved as settings, `typeName` "adamw", with its `weightDecay` always, as before the base had one).

### The base class

The base (`src/optimizers/optimizer.js`) holds what every update shares, so that a built-in optimizer writes only its rule: `updateCount()` (the step, "optimizer/step", as a float64 scalar), `oneMinusPower()` (1 − βᵗ in float64), and `updateEach(graph, ops, updates, learningRate, rule)`, which casts each gradient to the dtype of the update (float32 at least), lets the rule update its state (`slot(name)`: "optimizer/<variable>/<name>") and return `(weight) => newWeight`, and around it reads the weight (the master of one with master weights), decays it (`decayed()`) and assigns it back in its dtype. Adam's and AdamW's graphs are node for node what they were before (hashes pinned in `tests/unit/training/optimizer-rules.test.js`).

### Weight decay and clipping

Every optimizer takes `accumulationSteps` (the batches of one update, see model.md) and `weightDecay` (decoupled, as Keras's: `w -= learningRate * weightDecay * w` before the update, the factor one float64 scalar rounded once; nothing is emitted without it) and `excludeFromWeightDecay` (parts of variable names, matched as substrings), and `clipValue` (`ops.clip` of each gradient in its own dtype, before `clipNorm`).

### Learning rates and schedules

`learningRate` is a number, a function of the step, or a schedule (`schedules/`, `gw.optimizers.schedules`: `LearningRateSchedule` and Keras's six, whose `rateAt(step)` gives the rate in doubles on the host, step 0 first). A built-in schedule is saved inside its optimizer's settings (`{ "type": "cosineDecay", ... }`, `scheduleSettings()`); a function or a schedule of one's own makes them null. `CosineDecayRestarts` corrects the count of restarts that Keras's logarithm rounds to the period before at a period's start (`tests/unit/training/schedules.test.js`); otherwise the rates agree with Keras's (`tests/reference/keras-optimizers.test.js`).

## `model`

`model.create({inputs, outputs, losses, optimizer, metrics?, lossWeights?, sampleWeights?, generation?, resources?, compile?, distribution?})` resolves to a `Model` with `fit(dataset, { epochs, validationData?, earlyStopping?, reduceOnPlateau?, signal?, callbacks? })`, `evaluate(dataset, { weights? })`, `predict(input, { weights? })`, `export(callback, { optimizer?, quantize?, format? })`, `importWeights(source, { strict?, layout?, names? })` (a model file, or a safetensors file in GradWeaver's layout or PyTorch's, converted by layer type: see **Importing weights** in [model.md](model.md)), `getWeights({ names?, weights? })`, `setWeights(values, { strict? })`, `summary`, `generate(prompt, { length, temperature?, topK?, topP?, seed?, stop?, scores?, onToken? })` and `decoder()` (`feed`, `reset`, `dispose`) for a model created with `generation: true` (see **Generation** in [model.md](model.md)), `plan`, `diagnostics`, `distribution` and `dispose`. `weights: "master"` uses the float32 masters of narrow variables instead of their rounded values. `getWeights()` and `setWeights()` read and set the weights a model file holds, as tensors by name, and `summary()` gives the layers, their output shapes and their weights, and prints as a table (see **Weights by name** and **The summary** in [model.md](model.md)). `model.load(source, options?)` loads a saved model. `compile` takes `kernels`, `fusion`, `rewrites`, `fallback`, `accumulate` (what the products' float sums are added up in: `"float64"`, or `"float32"`, which `src/model/build/sums.js` gives every product and forward convolution of the model's graph through its `accumulate` attribute, so that the interpreter sums so too) and `precision`, the model's float dtype: the uniform precision plan of `src/precision/uniform.js`, which `create()` and `import()` apply to what they build (see **Precision plans** in [model.md](model.md)); a model keeps its compile options without it. `fallback: "resource:<id>"` names the resource of this instance that runs the ops a GPU's backend has no kernel for (any backend; see **The fallback policy** in [compiler-and-runtime.md](compiler-and-runtime.md)), with a diagnostic `op-on-fallback`. `plan()` gives each node's kernel, `dtype`, `computeDType` and `accumulateDType` (what the kernel declares, see **Kernel dtypes** in [compiler-and-runtime.md](compiler-and-runtime.md)).

`distribution` is `"replicas"`, `"sections"` or an object with that `mode` (`{ shares }`, or `{ layers, batch }`), checked in `src/model/distribution/options.js`; also of `model.import()` and `gw.precision.apply()` (which keeps the model's). `model.distribution()` gives `{ mode, resources }`, the mode "single" on one resource. How it works: [model.md](model.md).

## `precision`

`planOf(model)`, `apply(model, plan, { resources?, compile?, optimizer? })` and `suggest(model, { data, goal, dtypes?, resource? })`. A plan gives weights, by variable name, float dtypes, or `"int8"` and `"int4"` to those of two dimensions or more (scaled weights, see [core.md](core.md)), and layer outputs, by layer name, float dtypes; `apply()` makes a new model with it, and `suggest()` finds one by measuring. How they are built: **Precision plans** in [model.md](model.md). `apply()` takes `compile.precision` too: its uniform plan under the given plan's entries.

## `errors`

`CompileError` (with `diagnostics`), `OutOfMemoryError`, `DeviceRefusedError` (a GPU that its probe refused when its resource was added, with `backend`, `device` and `shortfalls`: `src/backend/gpu/probe.js`), `ResourceLostError`.

## Key design point

Layers form a graph via `.connect()` rather than a sequential array, and `model.create` takes explicit `inputs`/`outputs` layer references. Layers never execute anything: they emit hardware-neutral ops, and the graph is compiled per resource. Models bind to backend resources by string id (the `resources` option).
