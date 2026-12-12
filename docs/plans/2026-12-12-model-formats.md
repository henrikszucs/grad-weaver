# Plan: Model formats (ONNX export and import, PyTorch's .pt and .pth, Keras, TensorFlow.js, NumPy)

**Status:** proposed (2026-12-12). Nothing implemented. The owner approved the plan on 2026-12-12 with one change, now [decision 2](#decisions): one method in, `import()`, and one out, `export()`, for every format, ours included; and confirmed [decision 1](#decisions) the same day: `gw.data.readTensors()` and `writeTensors()` stay beside them. Decisions 3 to 8 wait for the owner.
**Date:** 2026-12-12
**Related:** the core plan's milestone 5 (the native format, and export to PyTorch) and its notes on ONNX's operator sets; [the training essentials plan](done/2026-12-10-training-essentials.md), whose step 7 (safetensors files, PyTorch's layouts) this builds on; the website's import pages (`docs/website/pages/docs/import/`), whose ONNX page says "Not implemented yet".

## Goal

A model should move between GradWeaver and the tools people already use, in both directions, without a Python step in between:

1. **ONNX export:** `export(callback, { format: "onnx" })` writes a `model.onnx` that ONNX Runtime (in Python, Node, the browser, on a phone) runs with `predict()`'s results.
2. **ONNX import:** `gw.model.import()` of an ONNX file gives a model that predicts what ONNX Runtime predicts, on every backend, and that can be **fine-tuned** with `fit()`. No other ONNX importer in JavaScript trains.
3. **PyTorch's own files:** `.pt`, `.pth` and `.bin` (what `torch.save()` writes: a zip of a pickle and the tensors' bytes) read by `importWeights()` and `gw.data.readTensors()`, with no Python and without ever running the pickle's code; and written by the PyTorch export as an option, beside safetensors.
4. **Keras's files:** `.keras` (Keras 3) and the older `.h5` loaded as whole models, their layers rebuilt from the file's configuration (the API is Keras's, so a Keras layer is a GradWeaver layer); `.weights.h5` into a model of one's own; and `.keras` written.
5. **TensorFlow.js's layers format** (`model.json` and its `.bin` shards) both ways, since it is Keras's configuration in JSON: the format the web's existing models are in.
6. **NumPy's `.npy` and `.npz`**, the plainest way weights travel.
7. **One way in and one way out for every format:** `gw.model.import()` reads a whole model and `model.importWeights()` weights, from our own `.gw` and from every format above; `model.export()` writes every format. They replace `load()` and `loadWeights()` (see [the API](#9-the-api)).
8. **Tests that prove each format with the tool that owns it:** a file written by PyTorch, Keras, ONNX Runtime's exporters or TensorFlow.js is read here, and a file written here is read there, with the outputs compared.

The library's rules hold throughout: no dependency of the package (every codec is ours, built on the platform: `DecompressionStream` for deflate, as the website's code already does), every reader runs in Node, Bun, Deno and the browser, and a model imported from any format runs and trains on every backend because it becomes ops like any other.

## What exists

- **Native format** (`src/model/file/`): `.gw`, the graph, the variables and a checkpoint's state. `gw.model.load()` reads only this.
- **PyTorch export** (`src/model/pytorch/`): `model.py`, a module whose `forward()` is the inference pass, written from the saved graph by a table of 72 ops (`OPS` in `ops.js`), and `model.safetensors`. Narrow dtypes PyTorch lacks are refused by name (`cannotExport`).
- **Safetensors** (`src/model/safetensors/`): read (`gw.data.readSafetensors()`, checked before anything is read, a 100 MB limit on the header) and written.
- **Importing weights** (`src/model/import/`): `loadWeights()` peeks at the first bytes to tell a `.gw` from a safetensors file; a plan per layout (`gradweaver.js`, `pytorch.js`) gives each weight a conversion (`convert.js`) of keys, expected shapes and values. PyTorch's layout walks the model's layer types, so a model loaded from a file, which has none, refuses it.
- **Keras:** the website's page "Import from TensorFlow" has a Python script that writes a Keras model's weights as safetensors under GradWeaver's names; `tests/reference/keras-import.test.js` runs it. Keras's weights already have our shapes (NHWC, kernels `[...size, in, out]`).
- **ONNX:** a page that says to save the initializers as safetensors in Python.
- **Byte reading** (`src/model/file/byte-reader.js`): chunks from a `Uint8Array`, a stream or an async iterable, `peek()` and `skip()`.
- **Python environments** (`src/dependency/python/environments.js`): `pytorch` (torch, safetensors, numpy) and `tensorflow` (tensorflow, keras, numpy). CI installs the PyTorch one only; the Keras tests skip there.
- **The simplifier** composes adjacent transposes (`src/core/compiler/program/simplify.js`), which the layout work of the ONNX import leans on.

## Formats at a glance

What each format holds decides what it can do here: a format that holds a graph can be a whole model, one that holds only tensors can fill a model built in code.

| Format | Holds | Read (this plan) | Written (this plan) | Proved against |
|---|---|---|---|---|
| ONNX (`.onnx`) | a graph of ONNX ops, its initializers | a whole model (`import()`), trainable; or its initializers as weights (`importWeights()`) | `export({ format: "onnx" })` | ONNX Runtime and `onnx.checker` (Python); files from `torch.onnx.export` and Keras's or tf2onnx's export |
| PyTorch (`.pt`, `.pth`, `.bin`) | a pickle: a state dict, a checkpoint dict, a whole module, or TorchScript | tensors (`readTensors()`, `importWeights()`) | weights, `export({ format: "pytorch", weights: "pt" })` | `torch.save` / `torch.load(weights_only=True)` |
| GradWeaver (`.gw`) | the graph, the variables, a checkpoint's state | everything (`import()`); weights (`importWeights()`) | `export()` (the default format) | our own tests, as now |
| Safetensors | tensors | already (`importWeights()`, as `loadWeights()` did) | already | already |
| Keras 3 (`.keras`) | configuration, weights (HDF5 inside a zip), compile settings | a whole model with its layers (`import()`); weights (`importWeights()`) | `export({ format: "keras" })` | `keras.saving.load_model` / `model.save` |
| Keras weights (`.weights.h5`), legacy Keras (`.h5`) | weights; the legacy file also the configuration | weights (`importWeights()`); the legacy file a whole model (`import()`) | no | Keras 3; tf_keras (Keras 2) for the legacy file |
| TensorFlow.js layers (`model.json` + `.bin`) | Keras's configuration in JSON, weights in shards | a whole model (`import()`) | `export({ format: "tfjs" })` | `@tensorflow/tfjs` in Node (`tf.loadLayersModel`, `model.save`) |
| NumPy (`.npy`, `.npz`) | one array; a zip of named arrays | tensors (`readTensors()`, `importWeights()`) | tensors (`gw.data.writeTensors()`) | `numpy.load` / `numpy.savez` |

## Design

### 1. Codecs: the bytes of each container, shared

Every format above is built from a few containers. Each gets a reader and, where we write it, a writer, in `src/formats/` (a new folder: codecs that know nothing of models, so that `readTensors()` and the model importers share them):

- **Zip** (`zip/`): `.pt`, `.keras`, `.npz`. The central directory is read first (from the end), so a stream is buffered only where the source is not a `Uint8Array`; ZIP64 (files over 4 GB, which `torch.save` writes for large models); stored and deflated entries (deflate through `DecompressionStream("deflate-raw")`); the CRC-32 checked. The writer writes stored entries, aligned to 64 bytes as `torch.save` aligns them, so that a reader can map a tensor without a copy.
- **Pickle** (`pickle/`): a reader that is a **stack machine with no calls**. It knows the opcodes of protocols 0 to 5, and a `GLOBAL` is never looked up: it becomes a reference by name (`torch._utils._rebuild_tensor_v2`), and `REDUCE`, `NEWOBJ` and `BUILD` of a reference become a record of what was asked for. A second step reads tensors out of those records by an allowlist, the same one as PyTorch's `weights_only=True` (`_rebuild_tensor_v2`, `_rebuild_parameter`, the storage types, `OrderedDict`, numbers, strings, tuples, lists, dicts). Nothing in the file can run, whatever it holds; a reference outside the allowlist is refused by default, and with `{ untrusted: "skip" }` passed over (see [decision 3](#decisions)). The writer writes only what a state dict needs, with protocol 2, as `torch.save` does.
- **Protobuf** (`protobuf/`): varints, fixed widths, length-delimited fields, packed repeats, and a schema per message as a table of field numbers. ONNX's messages (`ModelProto`, `GraphProto`, `NodeProto`, `AttributeProto`, `TensorProto`, `ValueInfoProto`, `TypeProto`, `OperatorSetIdProto`, `StringStringEntryProto`) are written down by hand from `onnx.proto`, the field numbers cited, in `src/model/onnx/schema.js`. Unknown fields are skipped, as protobuf requires. A tensor's raw bytes are not copied out of the file until they are wanted.
- **HDF5** (`hdf5/`): the part of HDF5 that h5py writes for Keras: superblocks 0, 2 and 3; object headers 1 and 2; groups by symbol table (B-tree 1 and local heap) and by link messages, compact and dense (fractal heap and B-tree 2, which large models use); datasets contiguous, compact and chunked, with the deflate and shuffle filters; little- and big-endian integers and floats; fixed and variable-length strings in attributes (the legacy `.h5` keeps its configuration and its layer names there). Anything else (other filters, references, compound types) is refused by name. The writer writes the simplest file Keras reads: superblock 2, compact groups, contiguous datasets.
- **NumPy** (`npy.js`): the `.npy` header (a Python literal of `descr`, `fortran_order`, `shape`, read by a small parser of that literal, never `eval`), Fortran order transposed on read; `.npz` is a zip of them.

Every reader checks what a header promises against the bytes before reading tensors (sizes, offsets, no overlaps, no cycles in HDF5's links, nesting limits in protobuf and pickle), as the safetensors and model-file readers do, and refuses a header past a limit (100 MB, the safetensors package's), so that a damaged or hostile file costs a refusal, not memory.

**Dtypes:** int64 and uint64 tensors, which PyTorch and ONNX use for every index and shape, are read as int32 and uint32 where every value fits, as the safetensors reader does; float64 stays float64; complex numbers and quantized PyTorch tensors (`_rebuild_qtensor`) are refused before anything is read. A tensor saved as a view (`torch.save` of a transposed tensor, or two tensors on one storage, as tied weights are) is read through its offset and strides.

### 2. PyTorch's files: reading

`torch.save()` writes a zip: `<name>/data.pkl` (the object), `<name>/data/<key>` (each storage's bytes), `<name>/byteorder` and `<name>/version`. The pickle names each storage with a persistent id (`("storage", FloatStorage, "0", "cpu", 1024)`), which the reader resolves to the entry `data/0`.

What a file holds, and what is made of it:

- **A state dict** (`model.state_dict()`): its keys, as they are.
- **A checkpoint**, a dict that holds a state dict among other things (`{"model": ..., "optimizer": ..., "epoch": 3}`, or Lightning's `{"state_dict": ...}`): the tensors under the one key whose value is a dict of tensors, or under the key the option `key` names (`"model"`, `"state_dict.encoder"`). Several candidates, and no `key`, is an error that lists them.
- **A whole module** (`torch.save(model)`): the pickle refers to the user's own class (`__main__.Net`), which the reader never builds; it reads the module's `_parameters`, `_buffers` and `_modules` out of the record of its state, and names the tensors as `state_dict()` would (`features.0.weight`). Refused unless `{ untrusted: "skip" }` (decision 3), since such a file is one that `torch.load(weights_only=True)` refuses too.
- **A TorchScript archive** (`torch.jit.save`, which also writes `code/` and `constants.pkl`): the same walk over the records of `__torch__.*` objects. The code is never read.
- **The format before PyTorch 1.6** (a pickle without a zip, magic number first): refused, saying to load and save it again with a recent PyTorch (see [open question 1](#open-questions)).

The tensors then go where safetensors' go: `gw.data.readTensors(source)` (decision 1) gives the same object as `readSafetensors()` (`entries`, `read()`, `close()`), and `importWeights()` takes the file through the same plans as a safetensors file, so `{ layout: "pytorch", names }` converts it layer by layer exactly as it converts one. `importWeights()` tells the file by its first bytes (`PK\x03\x04` and a `data.pkl` entry). The values are copied bit for bit; the only arithmetic is that of the layouts that exist (an LSTM's two biases added).

### 3. PyTorch's files: writing

`export(callback, { format: "pytorch", weights: "pt" })` writes `model.pt` (a state dict, as `torch.save(model.state_dict())` would) in place of `model.safetensors`, and `model.py`'s `load()` reads it with `torch.load(path, weights_only=True)`. Then the export needs only PyTorch, not the safetensors package. The writer is the zip writer and the pickle writer: a dict of `_rebuild_tensor_v2` records, a storage per tensor. `"safetensors"` stays the default (it is the safer format to hand on).

### 4. ONNX export

`export(callback, { format: "onnx", opset })` writes `model.onnx`: the inference pass, from what a saved model holds, as the PyTorch export does, so that a quantized and a loaded model export as any other.

- **Ops:** a table like the PyTorch export's (`src/model/onnx/export/ops.js`): each op of the saved graph becomes ONNX nodes, a primitive mostly one node (`add` → `Add`, `matmul` → `MatMul`, `reduceSum` → `ReduceSum` with axes as an input since opset 13), and a composite op either an ONNX op that computes the same (`softmax` → `Softmax`, `normalize` → `LayerNormalization` where its axes allow, `attention` → `Attention` from opset 23) or, where none does, its decomposition, which the compiler already has (`lower`). The table is complete when every op that `listOps()` gives is in it or in a list of ops that are never in an inference pass (gradients, `assign`, the random ops, which an inference pass has none of).
- **Where meanings differ**, the table writes the op so that it means ours: `mod` (ours has the divisor's sign: `Mod` with `fmod=0` for integers, a decomposition for floats), `round` (half to even in both), `cast` of a float to an integer (truncation in both, but the result of a NaN differs: documented, as on a GPU), integer `div`, and `resample` with Lanczos or area filters, which ONNX's `Resize` lacks: a `MatMul` by its table of taps, the same table that every backend builds (`resample-taps.js`), so the filters are TensorFlow's exactly.
- **Layout:** the model keeps its inputs channels last, as `predict()` takes them; a convolution becomes `Transpose`, `Conv` (kernel transposed once, at export, to `[out, in, ...size]`), `Transpose`. ONNX Runtime removes transposes that cancel; a layout pass of our own is [open question 2](#open-questions).
- **The batch:** the batch dimension is a symbolic dimension `batch`; a `reshape` that merges it with dimensions behind it writes `Reshape` with `0` and `-1`, or a shape built from `Shape` where that is not enough.
- **Dtypes:** float32, float16, bfloat16 and the integers as they are; int8 and int4 quantized weights (`export({ quantize })`, scaled weights) as their codes and scales with `DequantizeLinear` along the channel axis (int4 needs opset 21, before which its codes are int8, as in the PyTorch export); `fp8_e4m3` and `fp8_e5m2` from opset 19; any other narrow dtype is refused by name, as by the PyTorch export.
- **Opset:** 18 by default (what ONNX Runtime has run since 1.14, and what `torch.onnx.export` writes by default), 21 for int4, 23 for `Attention` and `RMSNormalization`; the option `opset` chooses, and an op the chosen opset lacks falls back to its decomposition.
- **Large models:** over 2 GB (protobuf's limit on a message) the tensors go to an external data file, `model.onnx.data`, as ONNX's external data does; the callback gets both files.
- **Metadata:** `producer_name` "GradWeaver", the version, the inputs' and outputs' names, and `metadata_props` that say the images are channels last.

ONNX Runtime agrees with `predict()` within float32 precision, as the GPUs and the PyTorch export do.

### 5. ONNX import

`gw.model.import(onnxFile, { losses, optimizer, ... })` translates the ONNX graph into GradWeaver's saved form (a graph, its inputs and outputs, its variables) and builds the model from it as a `.gw` file is built (`rebuildModel()`), so everything after is shared: compile, `predict()`, `fit()`, `export()`, every backend.

- **Ops:** a table from ONNX op type to a builder of our ops (`src/model/onnx/import/ops/`, a file per family), versioned by opset (an attribute that became an input, `axes` of `ReduceSum` at 13, is read either way). The first set is what `torch.onnx.export` (both exporters) and Keras's and tf2onnx's exports write for common models: the element-wise ops and activations (`Gelu`, `HardSwish`, `Mish`, ...), `MatMul`, `Gemm`, `Conv`, `ConvTranspose`, the pools, `BatchNormalization`, `LayerNormalization`, `GroupNormalization`, `InstanceNormalization`, `Softmax`, the reductions, `ArgMax`, `Reshape`, `Flatten`, `Transpose`, `Squeeze`, `Unsqueeze`, `Concat`, `Split`, `Slice`, `Gather`, `Expand`, `Tile`, `Pad`, `Resize`, `Where`, `Cast`, `CumSum`, `Einsum` (the products that are a `matmul` after transposes), `DepthToSpace`, `SpaceToDepth`, `LSTM`, `GRU`, `RNN` (as the recurrent layers' decompositions, over the fixed sequence length), `Attention`, `DequantizeLinear`, `Dropout` and `Identity`. An op outside the table is an error that lists every such op of the file with its node names, not only the first.
- **Constants and shapes:** a node whose inputs are all constants is evaluated at import with the reference kernels (`run()`), and becomes a constant; shape arithmetic (`Shape`, `Gather`, `Concat`, `Range`, `ConstantOfShape` feeding `Reshape` or `Expand`) is evaluated on shapes whose first dimension is the batch symbol. Inputs with other symbolic dimensions (a sequence length) need their size, through the option `shapes` (`{ tokens: [null, 128] }`), since our sequences have a length per model. What cannot be evaluated so (`NonZero`, a data-dependent shape) is refused with the node's name.
- **Control flow** (`If`, `Loop`, `Scan`) is refused; plain models from the exporters have none (see [not in this plan](#not-in-this-plan)).
- **Layout:** our convolutions and pools are channels last; an ONNX graph from PyTorch is channels first. A convolution's kernel is transposed once at import, and its input and output transposed around it; a layout pass then carries channels last through the ops that do not care (element-wise ops, the normalizations by their axis, pooling, `Concat` and `Slice` by their axis) so that most transposes meet and cancel in the simplifier. The model's inputs keep the file's layout by default, so that it takes what the original took; `{ channels: "last" }` makes an image input channels last.
- **Weights:** an initializer of a float dtype that a computation reads (not a shape, an index or an axis) becomes a variable, trained unless the option `trainable` (true, false, or a function of the name) says otherwise; `BatchNormalization`'s mean and variance become the layer's running averages, not trained. Variables are named from the initializers (`layer1.0.conv1.weight` → `layer1.0.conv1/weight`), so that `getWeights()` and `importWeights()` find them, and a model exported from PyTorch can take later weights from a `.pt` file of the same module with the default layout.
- **Training:** the imported graph is the inference pass; autodiff differentiates it like any other. `Dropout` becomes our dropout, active in the training pass (decision 4); `BatchNormalization` stays in inference form (its averages fixed), with a diagnostic, since ONNX's training form is rarely exported.
- **Weights only:** `importWeights(onnxFile)` reads the initializers alone, through the same plans as a safetensors file (the website's Python step goes away).

The target: a GradWeaver model exported to ONNX and imported again predicts the same values **bit for bit on the CPU** wherever each op maps back to itself, and a file from another tool agrees with ONNX Runtime within float32 precision.

### 6. Keras's files

Keras's configuration names each layer's class and its arguments (`{"class_name": "Conv2D", "config": {"filters": 16, "kernel_size": [3, 3], "padding": "same", ...}}`); our layers take the same options under camel-case names. So a Keras model is rebuilt **as layers**, and the result is the same as one built in code: layer types known, `summary()` as written, `{ layout: "pytorch" }` working on it later.

- **The mapping** (`src/model/keras/layers/`, a file per family of layers): Keras class → our class and options, with what differs translated (`kernel_size` → `kernelSize`, `use_bias` → `useBias`, activations, initializers and regularizers by their Keras names, `data_format: "channels_first"` refused). The `Functional` and `Sequential` structures and nested models become the same graph of `.connect()`; shared layers stay shared. A layer or an option we lack is an error that lists every one; `layers: { MyLayer: (config) => new MyLayer(...) }` maps a custom layer of the user's (`registered_name`), and a `Lambda` layer (Python code) is refused.
- **`.keras`** (a zip: `config.json`, `metadata.json`, `model.weights.h5`): the weights are under `layers/<name>/vars/0, 1, ...` in the order the layer made them; the mapping gives that order per layer type. The compile settings (`compile_config`: optimizer, losses, metrics) become ours where we have them, and the options of `import()` override them (and are needed where we do not). The optimizer's state (`optimizer/vars`) is read for Adam and AdamW, whose slots we have; another optimizer starts afresh, as for a `.gw` given another optimizer.
- **`.weights.h5`** (Keras 3's weights alone) into a model of one's own, through a plan `layout: "keras"` that walks the model's layers as `pytorch.js` does.
- **Legacy `.h5`** (Keras 2 and tf.keras): the configuration in the root's attribute `model_config`, the weights in `model_weights/<layer>/<layer>/<weight>:0`, named by the attributes `layer_names` and `weight_names`. Read as a whole model, and as weights.
- **Writing `.keras`** (`export({ format: "keras" })`): the same mapping the other way, for models built of layers (a model loaded from a `.gw` or imported from ONNX has no layer types: refused, as `{ layout: "pytorch" }` refuses it), with the HDF5 writer for the weights. Narrow dtypes are written in their master dtype, which Keras holds.

### 7. TensorFlow.js's layers format

`model.json` holds `modelTopology` (the Keras configuration, as in a legacy `.h5`) and `weightsManifest` (the shard files and, in order, each weight's name, shape, dtype and its quantization: uint8 and uint16 with a scale and minimum, or float16). The reader shares the Keras mapping; the shards come through the option `files: (name) => source`, since one `ModelSource` cannot hold several files. The writer writes one shard per 4 MB, as TensorFlow.js does. Its graph format (`tfjs_graph_model`, a TensorFlow graph) is not in this plan.

### 8. NumPy

`gw.data.readTensors()` reads `.npy` (one tensor, named by the option `name`, default `"array"`) and `.npz` (its entries' names without `.npy`); `gw.data.writeTensors(tensors, { format })` writes them, and safetensors and `.pt` too, so that a weight file of any of these can be made in JavaScript.

### 9. The API

One method in and one out, whatever the format, ours included:

| | Every format |
|---|---|
| A whole model | `gw.model.import(source, options)`: `.gw`, ONNX, `.keras`, legacy `.h5`, TensorFlow.js |
| Weights into a model | `model.importWeights(source, options)`: `.gw`, safetensors, `.pt` / `.pth` / `.bin`, ONNX initializers, `.weights.h5`, `.h5`, `.npz` |
| Writing | `model.export(callback, { format })`: `.gw` (the default), PyTorch, ONNX, `.keras`, TensorFlow.js |

They replace `gw.model.load()` and `model.loadWeights()` (step 1). A `.gw` gives back exactly what was saved (the graph, the optimizer's state, a checkpoint's counters), as `load()` did; another format is converted, and what cannot be mapped is refused by name. Options that only a conversion needs (`shapes`, `channels`, `layout`, `key`) are refused for a `.gw`, so that a mistaken option does not pass unseen. A format that holds no model (safetensors, `.pt`, `.npz`, `.weights.h5`) given to `import()` is refused with an error that names `importWeights()`.

`import` is a reserved word, but a property may have that name (`gw.model.import(...)`). In `src/types/model.d.ts` it is a function of another name re-exported as `import` (`export { importModel as import }`, which TypeScript accepts in a namespace of a declaration file, and a typed call `gw.model.import(...)` is checked; a plain `export function import` is a syntax error); in `src/model/index.js` it is a property of the namespace object.

Proposed shapes (decisions 1 and 2; the declarations change with the README's "Getting started", the examples, `api.md` and the website, as the rules say):

```ts
// gw.data
function readTensors(source: ModelSource, options?: { format?: "safetensors" | "pytorch" | "onnx" | "keras" | "numpy"; key?: string; name?: string; untrusted?: "refuse" | "skip" }): Promise<Safetensors>;
function writeTensors(tensors: Record<string, Tensor>, options: { format: "safetensors" | "pytorch" | "numpy" }): AsyncIterable<Uint8Array>;

// gw.model.import(source, options): a model of any format, told from its bytes, or given.
// Replaces gw.model.load(); ImportOptions replaces LoadOptions and holds its training options.
function importModel(source: ModelSource, options?: ImportOptions): Promise<Model>;
export { importModel as import };
interface ImportOptions extends Partial<TrainingOptions> {
    format?: "gradweaver" | "onnx" | "keras" | "tfjs";
    files?: (name: string) => Promise<ModelSource>;     // TensorFlow.js's shards, ONNX's external data
    shapes?: Record<string, (number | null)[]>;          // ONNX: the size of symbolic dimensions
    channels?: "file" | "last";                          // ONNX: the layout of image inputs
    trainable?: boolean | ((name: string) => boolean);   // ONNX: which initializers train
    layers?: Record<string, (config: object) => layers.Layer>;  // Keras: custom layers
}

// model.importWeights(source, options): weights of any format. Replaces model.loadWeights();
// ImportWeightsOptions replaces LoadWeightsOptions.
interface ImportWeightsOptions {
    strict?: boolean;
    format?: "gradweaver" | "safetensors" | "pytorch" | "onnx" | "keras" | "numpy";
    layout?: "gradweaver" | "pytorch" | "keras";
    names?: Record<string, string>;
    key?: string;
    untrusted?: "refuse" | "skip";
}

// model.export(callback, options): unchanged in shape, more formats
interface ExportOptions {
    format?: "gradweaver" | "pytorch" | "onnx" | "keras" | "tfjs";
    weights?: "safetensors" | "pt";                      // PyTorch
    opset?: number;                                      // ONNX, 18 by default
}
```

Formats are told from their bytes: the `.gw` magic; safetensors' length and `{`; a zip by its entries (`data.pkl` PyTorch, `config.json` with `model.weights.h5` Keras, `.npy` entries NumPy); HDF5's signature; NumPy's `\x93NUMPY`; JSON with `modelTopology` TensorFlow.js; and ONNX, which has no magic, by a `ModelProto` that parses with an `ir_version` and a graph. `format` overrides the guess, and a file that is none of these is an error that says what its first bytes look like.

## Steps

Each step lands with its tests, its documents and `dist/` rebuilt, and leaves the library working. The order puts first what users ask for most and what later steps share.

1. **One way in, one way out**: `gw.model.load()` becomes `gw.model.import()` and `model.loadWeights()` becomes `model.importWeights()`, for the formats they read today (`.gw` and safetensors), with no old names kept, since nothing is released yet (no tag, no news post); `src/model/import-model.js` tells the format from the bytes, so that each later step adds a reader to it. Everything that calls the old names changes in the same step: the declarations, the README's "Getting started", the examples, the website's pages and programs (and their shown output), `docs/architecture/api.md` and `model.md`, the tests.
2. **Zip and pickle** (`src/formats/zip/`, `src/formats/pickle/`): readers and writers, with their limits; unit tests on files built by hand, hostile ones included.
3. **Reading `.pt`, `.pth` and `.bin`**: `gw.data.readTensors()`; `importWeights()` of `.pt` files with every layout, state dicts, checkpoints (`key`), whole modules and TorchScript (`untrusted`), views and shared storages, every storage dtype. Reference tests against files PyTorch writes; the website's page "Import from PyTorch" loses its Python step.
4. **Writing `.pt`**: `export({ format: "pytorch", weights: "pt" })`, `writeTensors()`; `torch.load(weights_only=True)` reads it bit for bit.
5. **Protobuf and the ONNX export, first ops** (opset 18): dense, convolution, pooling, normalization and activation layers; the checker and ONNX Runtime agree with `predict()`.
6. **The ONNX export, complete**: every op of the table or a reason, attention, recurrent layers, resampling, quantized weights (opset 21), `Attention` (opset 23), external data; the website's ONNX page gains export.
7. **ONNX import, the graph**: the translation into the saved form, constant and shape evaluation, the batch symbol, `shapes`, the layout pass, initializers as variables; GradWeaver → ONNX → GradWeaver bit for bit on the CPU for the models of step 6.
8. **ONNX import, other tools' files**: the ops `torch.onnx.export` and Keras's or tf2onnx's exports write for common models (a ResNet, a MobileNet, a small transformer, an LSTM), fine-tuning with `fit()`, `importWeights()` of initializers; every backend runs an imported model (the conformance of its ops is already proved).
9. **HDF5 reading** (`src/formats/hdf5/`): what h5py writes for Keras, the dense groups and chunked, compressed datasets included.
10. **Keras import**: `.keras` and legacy `.h5` as whole models, `.weights.h5` with `layout: "keras"`, the compile settings and Adam's state.
11. **Keras and TensorFlow.js export, TensorFlow.js import**: the HDF5 writer, `export({ format: "keras" })`, `model.json` both ways.
12. **NumPy**: `.npy` and `.npz` read and written.
13. **Documents and examples**: the website's import pages (ONNX, PyTorch, TensorFlow; a new "Export" section with ONNX, Keras, TensorFlow.js), a page of formats with the table above, an example `examples/getting-started/13-formats/` (a model to ONNX and back, a `.pt` loaded, a `.keras` loaded), the README's features and its "Getting started", `docs/architecture/model.md`, `api.md`, the core plan's Status line.

Step 1 comes first, since every later step adds to its `import()`. Steps 3 and 4 need step 2 alone; 5 to 8 need only the protobuf codec; 9 to 11 need the zip reader of step 2. So after step 2, the PyTorch, ONNX and Keras lines can go on side by side; each step is sized to be done in one session.

## Where the code goes

```
src/formats/                  codecs that know no model (new; COVERS in tests/categories.js)
    zip/, pickle/, protobuf/, hdf5/, npy.js
src/model/torch-file/         a .pt's records → tensors (the allowlist, state dicts, modules, TorchScript), and the writer
src/model/onnx/
    schema.js                 ONNX's messages as protobuf field tables
    export/                   index.js (writeOnnx), ops.js and a file per family, layout.js, dtypes.js
    import/                   index.js (to the saved form), ops/ (a file per family), shapes.js (evaluation), layout.js, weights.js
src/model/keras/
    layers/                   Keras class ↔ our layer, a file per family; config.js (the structures); compile.js
    import.js, export.js, tfjs.js
src/model/import/keras.js     the plan of layout: "keras", beside gradweaver.js and pytorch.js
src/data/                     readTensors(), writeTensors(): the format told from the bytes, then the reader
```

Every file stays under 250 lines, a family of ops or layers a file each, as the rules say. `gw.model.import()` and `importWeights()` get a file of their own, `src/model/import-model.js` (the format told from the bytes, then its reader: `load.js` for `.gw`, `import/` for safetensors, and the new ones), and `save.js` gains only the dispatch of `export()` by format.

## Testing

What proves a format is the tool that owns it reading our file and us reading its file, on the same model, with the outputs compared.

| Category | What | Where |
|---|---|---|
| `unit/` | Each codec on bytes built in the test, and on hostile ones: a pickle whose `GLOBAL` is `os.system` (refused, never run; the reader has no call to run it with), truncated and overlapping zips, a zip bomb past the limit, protobuf lengths past the file, HDF5 links in a cycle, `.npy` headers that are not literals. Round trips through our own writers. `import()` and `importWeights()` telling every format from its bytes, `format` overriding the guess, and a model-only format given to `importWeights()` (or weights-only to `import()`) refused with an error that names the other. The ONNX import of hand-built graphs, op by op, against the interpreter, and the round trip GradWeaver → ONNX → GradWeaver bit for bit for a model of every layer family | `tests/unit/formats/` (new folder of `unit/`), `tests/unit/model/onnx-*.test.js`, `keras-*.test.js`, `torch-file*.test.js` |
| `unit/`, committed files | Small files written by the real tools, so that CI, which has no Keras, still reads Keras's bytes: a `.keras`, a legacy `.h5`, a `.weights.h5`, a TensorFlow.js `model.json` and shard, `.pt` files of every kind (state dict, checkpoint, module, TorchScript, protocol 4, a view, a pre-1.6 file to refuse), ONNX files from both of PyTorch's exporters. Together under 300 KB, made by one script (`tests/unit/model/formats/make.py`) whose output is committed with it | `tests/unit/model/formats/` |
| `reference/` | PyTorch: models of each layer family saved with `torch.save` in each shape, read here, outputs bit for bit after `importWeights()`; our `.pt` read with `torch.load(weights_only=True)`, bit for bit. ONNX: our export through `onnx.checker.check_model(full_check=True)` and ONNX Runtime at opsets 18, 21 and 23, within float32 of `predict()`; torchvision's ResNet-18 and MobileNet v3 and a small transformer and LSTM written in torch, exported by `torch.onnx.export`, imported here, within float32 of ONNX Runtime, and one step of `fit()` against torch's own gradient for a small one. Keras: a model of each layer family saved as `.keras` and as `.h5`, loaded here, within float32 of Keras's `predict()`; our `.keras` loaded by `keras.saving.load_model`; Keras's ONNX export imported here | `tests/reference/pytorch-files.test.js`, `onnx-export.test.js`, `onnx-import.test.js`, `keras-files.test.js` |
| `reference/`, Node | TensorFlow.js both ways, where `@tensorflow/tfjs` is installed: its `model.save()` read here, ours read by `tf.loadLayersModel()`; ONNX Runtime for Node (`onnxruntime-node`) on our export, as a second runtime, where installed | `tests/reference/tfjs-files.test.js` |
| `browser/` | One page: an exported ONNX file and a `.pt` read in each engine (the readers use `DecompressionStream` and nothing of Node) | `tests/browser/pages/formats.html` |

- **The environments:** `npm run dependency` gives the `pytorch` environment `onnx`, `onnxruntime`, `onnxscript` (which `torch.onnx.export`'s current exporter needs) and `torchvision` (CPU); the `tensorflow` environment `tf2onnx` where it installs on its Python (it lags new Pythons; its tests skip without it); `--packages` gets `@tensorflow/tfjs` and `onnxruntime-node` as optional dev packages. CI installs the PyTorch environment, so the PyTorch and ONNX reference tests run there under `GRADWEAVER_STRICT`; the Keras ones skip, and the committed files cover reading Keras there.
- **A fixed bug** in a reader gets its file in `tests/unit/formats/formats-edge-cases.test.js`, its bytes made in the test where they are small.
- **The website's programs:** the import pages' code blocks run in `tests/website/website-programs.test.js` as before; the Python blocks that the new readers make unnecessary are removed, not left to drift.

## Risks

- **The ONNX import's layout pass** is where importers of channels-first graphs into channels-last engines get complicated (onnx2tf spends most of its code there). If carrying channels last through the graph is not done well, a model runs with a transpose per convolution, correctly but slower. The fallback is correct by construction; the pass is measured on the ResNet and MobileNet of step 8 (transposes left, step time against a model built in code), and [open question 2](#open-questions) asks whether the export should share it.
- **Shapes computed at run time** in exported graphs (`Shape` → `Gather` → `Concat` → `Reshape`, everywhere in transformers from `torch.onnx.export`) must all evaluate at import against a batch symbol. A pattern that does not is a refusal; the tests of step 8 are chosen to find them early.
- **ONNX's op semantics differ in corners** (NaN in `Max` and `Min`, `Resize`'s coordinate modes, `Mod`, integer casts). The rule is the GPUs': within float32 precision, NaN through as NaN where both promise it; every difference found is a line in the op table's comment and a case in the tests.
- **HDF5 is large.** The subset is what h5py writes for Keras; a file from another writer may use parts it lacks, and is refused by name (the part, not "invalid file").
- **Keras's options outrun ours** (constraints, `dtype` policies, masking details, layers we lack). Each is either mapped, refused by name, or (a constraint, which only training applies) loaded with a diagnostic. The list of layers mapped is on the website, as the PyTorch modules' table is.
- **Python packages lag Python** (TensorFlow only as a release candidate on Python 3.14; tf2onnx and tensorflowjs later still): the committed files keep the readers tested where the packages are missing.
- **Size:** the codecs and importers add to the bundle. They are reached only from `import()`, `importWeights()`, `export()` and `readTensors()`, which the bundle holds anyway; the build's size before and after each step goes into its notes, and a split into a module loaded on demand is [open question 4](#open-questions).

## Not in this plan

- **Running an ONNX file with ONNX Runtime** as a backend (the core plan's `claim()`): GradWeaver runs the imported graph itself, which is what makes it trainable everywhere. A backend that hands an imported graph to ONNX Runtime Web is a separate plan, if wanted.
- **ONNX's control flow** (`If`, `Loop`, `Scan`) and training artifacts (ONNX Runtime's training graphs): our graphs have no control flow to map them to.
- **TensorFlow's SavedModel and TFLite, Core ML, Paddle, MXNet, Caffe:** for each, a converter to ONNX exists (tf2onnx reads SavedModel and TFLite), and the documents say so. TensorFlow.js's graph format likewise.
- **GGUF** (llama.cpp's weights, with its block quantizations): useful for language models, whose layers (rotary positions, RMS normalization, grouped attention) are partly here; its tensor reader is small, but loading a real model needs its architectures' layouts. [Open question 3](#open-questions).
- **Writing TorchScript**, or a `.pt` of a whole module: `model.py` and a state dict are what a PyTorch user loads.
- **The legacy `.pt` format** before PyTorch 1.6, unless [open question 1](#open-questions) says otherwise.

## Decisions

Proposed; each waits for the owner.

1. **One reader and one writer of tensor files, `gw.data.readTensors()` and `writeTensors()`** (decided by the owner on 2026-12-12), for every format, beside `import()`, `importWeights()` and `export()`: they serve where there is no model, such as looking into a file, or making one in JavaScript. `readTensors()` gives the object `readSafetensors()` gives; `readSafetensors()` stays, as `readTensors(source, { format: "safetensors" })`. (Rather than a reader per format in the namespace, or tensors only through options of `importWeights()` and `export()`, which need a model.)
2. **One method in and one out, for every format** (decided by the owner on 2026-12-12): `gw.model.import()` reads a whole model and `model.importWeights()` weights, from any format, `.gw` included, told from the bytes; `model.export()` writes any format, by `format`. They replace `load()` and `loadWeights()`, which are removed rather than kept as other names, since nothing is released yet. (Not a method per format, such as `gw.model.importOnnx()`, nor `load()` for our format beside `import()` for others', which the owner considered first.)
3. **The pickle reader never runs anything, and refuses what `weights_only=True` refuses by default**: a whole module or a TorchScript archive needs `{ untrusted: "skip" }`, which reads their tensors and passes over everything else. Even with it, no code runs; the option is there so that a user knows the file was of a kind PyTorch itself treats with care.
4. **An imported ONNX `Dropout` drops in training**, at the file's ratio, so that fine-tuning an imported model regularizes as the original did; inference is unchanged.
5. **Initializers of an imported ONNX model train by default**, except normalization averages; `trainable: false` freezes them all.
6. **`importWeights()` of a `.pt` file keeps the default layout `"gradweaver"`**, as for safetensors: the layout is a property of the model that saved the file, not of its container, and the same rule for every container is easier to remember. (The other way: `"pytorch"` by default for a `.pt`, since almost every such file has PyTorch's layout.)
7. **ONNX opset 18 by default**, higher only by option or where a dtype needs it (an int4 weight raises it to 21 with a diagnostic, rather than widening the codes).
8. **The importers rebuild layers where the file has them** (Keras, TensorFlow.js), and a graph where it has only a graph (ONNX), and the documents say what each allows afterwards (`layout: "pytorch"`, `summary()` by layer, Keras export).

## Open questions

1. **The format before PyTorch 1.6** (a plain pickle, then each storage's bytes): refuse, as proposed, or read? It is a few hours more on the same pickle reader; files of that age are found in old repositories and papers' releases.
2. **A shared layout pass for export and import**: should the ONNX export also write channels-first convolutions with the transposes carried to the edges, rather than leave it to ONNX Runtime's optimizer? Other runtimes (some mobile ones, TensorRT's parser) optimize less.
3. **GGUF**: in this plan as a reader of tensors (with Q4_0, Q8_0 and the K-quantizations dequantized, or kept as our codebook and int4 dtypes where they match), or a plan of its own with the language models it is for?
4. **The bundle:** keep every format in `dist/gradweaver.mjs`, or move the importers and exporters into a second entry (`gradweaver/formats`) that `import()`, `importWeights()` and `export()` import on demand? The second keeps the core small for the website's demos, but adds an entry to the package and the build.
5. **ONNX import on several resources and remote peers:** the imported graph is an ordinary saved graph, so it should work as a `.gw` does; confirm by a test in step 8, or leave it to the distributed training plan's tests?
