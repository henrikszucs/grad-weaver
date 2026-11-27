# AGENTS.md

This file provides guidance to AI coding agents (such as Claude Code) when working with code in this repository.

## Project state

GradWeaver (formerly "WebDL") is a **planned** hardware-independent neural network library (CPU/WebGL/WebGPU backends, distributed training, Keras-like API, PyTorch export). See `README.md` for the target API. The repository is an early scaffold, not a working implementation:

- `src/index.d.ts` has hand-written TypeScript declarations for the target API (`declare module "gradweaver"`, default export `gw`). Together with the README "Getting started" example it is the spec.
- `src/index.js` (the build entry point), `src/uninstall.js`, and `tests/test.js` are **empty files**.
- `src/build.js` is the only implemented script (see [Build](#build)).
- `src/losses/`, `src/model/`, `src/ops/` may exist locally as empty directories, but git does not track them until they contain files.
- `src/icons/` holds the project icons: `icon.svg`, `icon-256.png`, `origin.jpg`.
- The GitHub repository is `henrikszucs/grad-weaver`; `package.json` metadata points there. There is no `main`, `exports`, or `type` field yet. `engines` requires Node >= 24 (the plans rely on `using` declarations and `Float16Array`; ESLint 10 alone would need >= 20.19).

When asked to implement functionality, treat `src/index.d.ts` as the source of truth for the public API shape (namespaces: `backend`, `data`, `ops`, `activations`, `initializers`, `layers`, `losses`, `metrics`, `optimizers`, `model`, `errors`; plus `gw.memory()` and `gw.version`). The README "Getting started" example and the mock-ups in `examples/` show it in use and must stay consistent with it: when the declarations change, update them in the same change. The examples do not run yet (nothing is implemented) and import the package by name (`"gradweaver"`).

API conventions (stated at the top of `src/index.d.ts`): every class is created with `new` and takes one options object; anything that touches a device returns a Promise; options have defaults wherever a sensible one exists; layers, losses, metrics and activations are all written with the same op builder; tensors and models are freed with `dispose()` or `using`.

## Commands

```sh
npm install         # dev tooling only: rollup, uglify-js, eslint, @stylistic/eslint-plugin (all devDependencies)
npm run build       # node ./src/build.js: bundle + minify src/index.js into dist/
npm test            # node ./tests/test.js: currently a no-op (file is empty)
npm run lint        # eslint .: enforces the code style below on every JS file (config: eslint.config.mjs); add --fix to auto-fix
npm run uninstall   # node ./src/uninstall.js: currently a no-op (file is empty)
```

TypeScript is not a dependency. Check the declarations with `npx -p typescript tsc --noEmit src/index.d.ts` (plain `npx tsc` fetches the deprecated `tsc` package instead). To check the examples against them, add `--allowJs --checkJs --noImplicitAny false --target esnext --module nodenext --lib esnext,dom` and the example files; errors about `node:fs`, `process` and `ws` are expected, because their type packages are not installed. No test runner is set up yet; native `node:test` would need no extra dependency.

## Code style

- JavaScript and TypeScript strings use double quotes (`"`). Use template literals only when interpolating (`${...}`); never use single quotes.
- Indent with 4 spaces, never tabs. This applies to JS, TS and JSON files, and to code examples in Markdown docs.
- `npm run lint` enforces both rules for `.js`, `.mjs` and `.cjs` files via `@stylistic/eslint-plugin` (`switch` cases are indented one level). TypeScript, JSON and Markdown code examples are not linted, so follow the rules there by hand.

## Build

`src/build.js` runs Rollup on `src/index.js`, then minifies each bundle with UglifyJS:

- `dist/gradweaver.mjs`: ES module (UglifyJS `module: true`)
- `dist/gradweaver.cjs`: CommonJS (UglifyJS `toplevel: true`; keeps Rollup's `"use strict"`)
- a `.map` next to each, with paths relative to `dist/` and the source contents embedded

`dist/` is deleted and recreated on every build, and is gitignored. While `src/index.js` is empty, Rollup warns `Generated an empty chunk`.

Module format: library code in `src/` is bundled as ES modules, so use `import`/`export`. `src/build.js` itself is CommonJS (`require`) because `package.json` has no `"type"`. If `"type": "module"` is added later, rename it to `build.cjs` and update the `build` script.

## Architecture

The public API is a single namespaced object `gw` (default export; see the end of `src/index.d.ts`). No namespace is implemented yet. The empty `src/losses/` and `src/model/` folders suggest one `src/` subfolder per namespace, with `src/ops/` for shared tensor ops.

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

- `docs/plans/` holds design plans. Read `core-architecture.md` (ops, variables, layer wiring, kernels, backend interface, compiler, data parallelism, saving, compatibility, hardware-specific optimization) before implementing ops, layers or backends. `desktop-gpu-acceleration.md` covers the CUDA/ROCm/WebGPU backend strategy and remote peers (a remote resource is always another GradWeaver instance). The user-facing API from the plans is declared in `src/index.d.ts`; the extension API (`ops.define`, `registerKernel`, `registerRewrite`, `dtypes.define`) and the precision API are planned but not declared yet. `docs/plans/done/` is an empty placeholder (holds a `.gitkeep`). There is no docs site yet.
- `examples/` (repo root) is for runnable, beginner-facing example code; docs should link to it rather than duplicate it. It currently holds mock-ups of the planned API (`01-getting-started.mjs` to `05-distributed/`), which do not run until the library is implemented. They are linted by `npm run lint`.
- `dist/` is build output (gitignored).
