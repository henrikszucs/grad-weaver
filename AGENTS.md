# AGENTS.md

This file provides guidance to AI coding agents (such as Claude Code) when working with code in this repository.

## Project state

GradWeaver (formerly "WebDL") is a hardware-independent neural network library in early development (planned: CPU/WebGL/WebGPU backends, distributed training, Keras-like API, PyTorch export). See `README.md` for the target API. Milestones 1 and 2 of `docs/plans/core-architecture.md` are implemented, and milestone 3 for the `"js"` backend: models train, evaluate and predict on the CPU through compiled executables. Not implemented: saving and loading, the WGSL emitter and every backend other than `"js"`, composite ops and rewrite rules, several resources and remote peers:

- `src/index.d.ts` has hand-written TypeScript declarations for the **whole target API** (a module with default export `gw`; `package.json` `types` points at it). It is the spec, and far ahead of the implementation.
- `src/index.js` (the build entry point) exports every namespace of the declarations. What is declared but not implemented throws an error saying "is not implemented yet": `Model.export`, `Model.loadWeights`, `model.load`, compile options other than `kernels` and `fusion`, more than one resource, backends other than `"js"`, and `backend.Channel`/`createChannel`/`offerResources`. Replace those stubs as milestones land.
- The graph, op builder, autodiff, interpreter and variable store are internal modules (see [Architecture](#architecture)); tests import them directly from `src/`.
- `src/uninstall.js` is an empty file. `src/build.js` is the build script (see [Build](#build)).
- `src/losses/` and `src/model/` may exist locally as empty directories, but git does not track them until they contain files.
- `src/icons/` holds the project icons: `icon.svg`, `icon-256.png`, `origin.jpg`.
- The GitHub repository is `henrikszucs/grad-weaver`; `package.json` metadata points there. It is an ES module package (`"type": "module"`) with `exports` for `import` (`dist/gradweaver.mjs`), `require` (`dist/gradweaver.cjs`) and `types`. `engines` requires Node >= 24 (the plans rely on `using` declarations and `Float16Array`; ESLint 10 alone would need >= 20.19).

When asked to implement functionality, treat `src/index.d.ts` as the source of truth for the public API shape (namespaces: `backend`, `data`, `ops`, `activations`, `initializers`, `layers`, `losses`, `metrics`, `optimizers`, `model`, `errors`; plus `gw.memory()` and `gw.version`). The README "Getting started" example and the mock-ups in `examples/` show it in use and must stay consistent with it: when the declarations change, update them in the same change. Examples import the package by name (`"gradweaver"`); see [Repo layout notes](#repo-layout-notes) for which of them run.

API conventions (stated at the top of `src/index.d.ts`): every class is created with `new` and takes one options object; anything that touches a device returns a Promise; options have defaults wherever a sensible one exists; layers, losses, metrics and activations are all written with the same op builder; tensors and models are freed with `dispose()` or `using`.

## Commands

```sh
npm install         # dev tooling only: rollup, uglify-js, eslint, @stylistic/eslint-plugin (all devDependencies)
npm run build       # node ./src/build.js: bundle + minify src/index.js into dist/
npm test            # node --test "tests/**/*.test.js": native node:test, no dependency; build first, or tests/dist.test.js is skipped
npm run lint        # eslint .: enforces the code style below on every JS file (config: eslint.config.mjs); add --fix to auto-fix
npm run uninstall   # node ./src/uninstall.js: currently a no-op (file is empty)
```

TypeScript is not a dependency. Check the declarations with `npx -p typescript tsc --noEmit src/index.d.ts` (plain `npx tsc` fetches the deprecated `tsc` package instead). To check the examples against them, run `npx -p typescript tsc --noEmit --allowJs --checkJs --noImplicitAny false --target esnext --module nodenext --lib esnext,dom examples/*.mjs examples/05-distributed/*.mjs`; the examples import `"gradweaver"`, which resolves to this package through its `exports`. Errors about Node built-ins (`node:fs`, `process`, `import.meta.filename`) and `ws` are expected, because their type packages are not installed. Run one test file with `node --test tests/kernels.test.js`, or one test with `--test-name-pattern="matmul"`. CI (`.github/workflows/ci.yml`) runs lint, tests and the build on Node 24; it uses `npm install` because `package-lock.json` is gitignored.

## Code style

- JavaScript and TypeScript strings use double quotes (`"`). Use template literals only when interpolating (`${...}`); never use single quotes.
- Indent with 4 spaces, never tabs. This applies to JS, TS and JSON files, and to code examples in Markdown docs.
- `npm run lint` enforces both rules for `.js`, `.mjs` and `.cjs` files via `@stylistic/eslint-plugin` (`switch` cases are indented one level). TypeScript, JSON and Markdown code examples are not linted, so follow the rules there by hand.

## Build

`src/build.js` runs Rollup on `src/index.js`, then minifies each bundle with UglifyJS:

- `dist/gradweaver.mjs`: ES module (UglifyJS `module: true`)
- `dist/gradweaver.cjs`: CommonJS (UglifyJS `toplevel: true`; keeps Rollup's `"use strict"`)
- a `.map` next to each, with paths relative to `dist/` and the source contents embedded

`dist/` is deleted and recreated on every build, and is gitignored. Only code reachable from `src/index.js` is bundled, so internal modules that the entry point does not use yet are left out.

Module format: the package is `"type": "module"`, so every `.js` file in `src/` and `tests/` is an ES module (`import`/`export`, relative imports with the `.js` extension). The build script `src/build.js` is an ES module too. The library uses private class fields; UglifyJS handles them, but check the build after adding newer syntax.

## Architecture

The public API is a single namespaced object `gw` (default export; see the end of `src/index.d.ts`). The source layout follows "Proposed source layout" in the core plan: one `src/` subfolder per namespace, `src/core/` for internals, `src/ops/` for op definitions and kernels.

Implemented internals:

- `src/core/dtype.js`: dtype registry (`float16`/`32`/`64`, `int8`/`16`/`32`, `uint8`/`16`/`32`, `bool`; no 64-bit integers), promotion and casting. Every op and kernel must work for all of them: kernels allocate their result from the output dtype and never assume `Float32Array`. `src/core/packed.js`: packed (narrow) dtypes with 1 to 32 bits per element, each built from a codec (`codeOf`/`valueOf`). The public way to describe one is a class in `src/dtypes/` (`gw.dtypes.Integer`, `Float`, `Codebook`); each object has a `name` that states its layout (`int5`, `float6_e3m2`, `float16_e5m10_ieee`, `float8_e4m3_nan`), and `getDType`/`hasDType` accept a name or such an object and create the dtype on first use, so they accept names that `listDTypes` does not show yet. Graphs store names only. A plain `float…_e…m…` name always means no infinity and no NaN; the industry formats have their own names (`fp4_e2m1`, `fp8_e4m3`, `fp8_e5m2`, `bfloat16`). Native integers wrap on overflow; packed ones saturate. There are no 64-bit integers. Tensors store them as packed bytes; kernels calculate in `dtype.array` (float32 or int32) and the interpreter quantizes results, so kernels need no special cases for them. `src/core/tensor.js`: immutable host-memory `Tensor`; internal code reads its values through the `VALUES` symbol. `src/core/memory.js`: counters behind `gw.memory()`.
- `src/ops/registry.js`: `defineOp` with declared attributes and `shape`/`dtype` rules. `src/ops/definitions/` registers the built-in ops; `src/ops/reference/` has their JavaScript reference kernels (one per op, except `input`, `constant`, `read`, `assign`, which the interpreter handles). **A new op needs a definition, a reference kernel, and tests in `tests/graph.test.js` (rules) and `tests/kernels.test.js` (values).**
- `src/core/graph/`: `Graph` (append-only node list, variables, inputs), `SymbolicTensor`, `Variable`, the op builder (`createBuilder(graph)`, one method per op) and shape helpers. `BATCH` marks the batch dimension; shape rules may copy it but not calculate with it.
- `src/core/runtime/`: `run(graph, {feeds, fetches, variables, assign})` interprets a graph with the reference kernels; `VariableStore` holds variable values between steps. Reads see start-of-step values; assignments apply together at step end.
- Values inside the interpreter are never mutated, which is why kernels such as `reshape` may share data instead of copying. Keep it that way.

- `src/core/compiler/autodiff.js`: `gradients(graph, ops, target, sources)` emits the backward pass as more ops. Every op with inputs has a `grad` rule in its definition; **a new op needs one too, and a numerical check in `tests/autodiff.test.js`**. Gradients of packed dtypes are kept in the native float they widen to.
- `src/core/random.js`: Philox4x32-10 counter-based generator (`Random(seed, name)`), used by initializers and by `Dataset` shuffling and splitting. Do not use `Math.random()` in the library: results must be repeatable from a seed.
- **Two ways to run a step, which must agree bit for bit.** `run()` in `src/core/runtime/interpreter.js` executes a graph node by node with the reference kernels; it is the reference and stays simple. `Executable` in `src/core/runtime/executable.js` is what `Model` uses: it compiles a step (`src/core/compiler/program.js` simplifies, `src/core/compiler/fusion.js` groups element-wise instructions, `src/backend/js/emit.js` generates one JavaScript loop per group), picks kernels from the registry (`src/backend/kernels.js`), and plans memory. `tests/compiler.test.js` runs both and compares exactly. **Any change to an op, a kernel, a simplification or the emitter must keep that equality**: a new element-wise op needs an entry in the emitter's `EXPRESSION` table (or it simply is not fused), and a simplification may only be added if it is exact for NaN, -0 and every dtype.
- `src/backend/js/index.js` is the `"js"` backend module: its device (memory accounting per resource) and its kernels. Every reference kernel is registered as `js.<op>.reference`; `js.matmul.rows` is a faster alternative with identical results. Kernels receive `output.data`, a buffer to write into, and must not assume it is zeroed.
- `src/core/graph/serialize.js`: `serializeGraph`, `deserializeGraph` and `hashGraph`. Deserializing goes through the op registry, so data cannot run code.
- `src/model/build.js` turns layers, losses, metrics and the optimizer into **one** `Graph` that holds the training pass, the inference pass, the metric updates and the optimizer update. `src/model/index.js` (`Model`) runs it through one `Executable` per kind of step (train, evaluate, predict, metrics), each with its own fetches and its own list of `assign` nodes. Calls on a model are queued; a call made from inside a `fit` callback runs at once.
- `src/layers/layer.js`: a layer's wiring lives under a symbol (`layerState`), not in private fields, because `share()` creates a node whose prototype is the original layer. `src/data/dataset.js` exposes its batches to the model through the `BATCHES` symbol.
- **Default names and the build.** The build shortens class names, so nothing in `src/` may rely on `constructor.name` or `new.target.name`. Built-in layers, losses and metrics set `static typeName`; errors set `this.name` explicitly. `tests/dist.test.js` trains a model through both bundles to catch this kind of problem.

The namespaces below are the declared API. Within them, only what the stubs listed under [Project state](#project-state) cover is missing.

- **`backend`**: `addResource({id?, backend, device?, options?})` registers a compute resource and resolves to its id; `removeResource`, `isAvailable(name)`, `listResources()`. Backend names: `"js"` (CPU, the default), `"webgpu"`, `"webgl"`, `"cuda"`, `"rocm"`, `"remote"` (distributed computing), and `"auto"` (the fastest local one available). `offerResources(channel, {resources})` shares local resources with another GradWeaver instance over a `Channel`: a transport-independent object on which the application sets `send` and optional `onClose`/`onError` callbacks, and calls `receive(bytes)` and `close()`. `createChannel(socket)` builds one for a WebSocket, Worker or MessagePort. The library does no networking itself.
- **`data`**: `Tensor(data, shape, {dtype?})` with async `data()` and `dispose()`; `Dataset(loader, options)`, where `loader` is an async function mapping one data definition to one sample `{x, y}` without a batch dimension. `.add(...defs)` registers definitions, and `.split(ratio)` moves a share into a new dataset.
- **`ops`**: the op builder (`OpBuilder`), `SymbolicTensor` and `Variable` types that custom layers, losses, metrics and activations are written with; `ops.BATCH` marks the batch dimension.
- **`activations`**: `define(name, fn)`; layers accept a registered name or a function.
- **`initializers`**: `Initializer` base class; `Zeros`, `HeNormal`.
- **`layers`**: `Layer` base class with `.connect(...sources)` for graph wiring (Keras functional style, not sequential; returns the layer), `.output(index)` and `.share()`. Custom layers override `build` (declare variables with `addVariable`) and `call(inputs, ops, context)`. Concrete layers: `Input`, `Flatten`, `Dense`. Any layer given a `shape` option acts as a model input.
- **`losses`** / **`metrics`**: `Loss` / `Metric` base classes (custom ones are written in ops); `MeanSquaredError`, `PSNR`. `losses[i]` pairs with `outputs[i]`.
- **`optimizers`**: `Optimizer` base class; `Adam`. `learningRate` may be a function of the step.
- **`model`**: `model.create({inputs, outputs, losses, optimizer, metrics?, lossWeights?, resources?, compile?})` resolves to a `Model` with `fit`, `evaluate`, `predict`, `export(callback, options?)`, `loadWeights`, `plan` and `dispose`. `model.load(source, options?)` loads a saved model.
- **`errors`**: `OutOfMemoryError`, `ResourceLostError`.

Key design point: layers form a graph via `.connect()` rather than a sequential array, and `model.create` takes explicit `inputs`/`outputs` layer references. Layers never execute anything: they emit hardware-neutral ops, and the graph is compiled per resource. Models bind to backend resources by string id (the `resources` option).

## Repo layout notes

- `docs/plans/` holds design plans. Read `core-architecture.md` (ops, variables, layer wiring, kernels, backend interface, compiler, data parallelism, saving, compatibility, hardware-specific optimization) before implementing ops, layers or backends. `desktop-gpu-acceleration.md` covers the CUDA/ROCm/WebGPU backend strategy and remote peers (a remote resource is always another GradWeaver instance). The user-facing API from the plans is declared in `src/index.d.ts`; the extension API (`ops.define`, `registerKernel`, `registerRewrite`) and the precision API are planned but not declared yet. `docs/plans/done/` is an empty placeholder (holds a `.gitkeep`). There is no docs site yet.
- `examples/` (repo root) is for runnable, beginner-facing example code; docs should link to it rather than duplicate it. `01-getting-started.mjs` and `02-custom-layers.mjs` run (`npm run build`, then `node examples/<file>`; they import the package by name, which resolves to `dist/`). `03` to `05` are mock-ups of API that is not implemented yet and say so in their first line; update that line when they start to work. All are linted by `npm run lint`.
- `dist/` is build output (gitignored).
