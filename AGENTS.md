# AGENTS.md

This file provides guidance to AI coding agents (such as Claude Code) when working with code in this repository.

## Project state

GradWeaver (formerly "WebDL"; the README heading still uses the old name) is a **planned** hardware-independent neural network library (CPU/WebGL/WebGPU backends, distributed training, Keras-like API, PyTorch export). See `README.md` for the target API. The repository is an early scaffold, not a working implementation:

- `src/index.d.ts` has hand-written TypeScript declarations for the target API (`declare module "gradweaver"`, default export `gw`). Together with the README "Getting started" example it is the spec.
- `src/index.js` (the build entry point), `src/uninstall.js`, and `tests/test.js` are **empty files**.
- `src/build.js` is the only implemented script (see [Build](#build)).
- `src/losses/`, `src/model/`, `src/ops/` may exist locally as empty directories, but git does not track them until they contain files.
- `src/icons/` holds the project icons: `icon.svg`, `icon-256.png`, `origin.jpg`.
- The GitHub repository is `henrikszucs/grad-weaver`; `package.json` metadata points there. There is no `main`, `exports`, or `type` field yet. `engines` requires Node >= 24 (the plans rely on `using` declarations and `Float16Array`; ESLint 10 alone would need >= 20.19).

When asked to implement functionality, treat `src/index.d.ts` and the README "Getting started" example as the source of truth for the public API shape (namespaces: `backend`, `layers`, `initializers`, `losses`, `metrics`, `optimizers`, `data`, `model`). Known inconsistencies between them:

- The README calls `gw.initializers.HeNormal()` and `gw.optimizers.Adam({...})` without `new`, but the declarations make them classes.
- The README "Getting started" imports `src/gradweaver.mjs`, which does not exist. The "Installation" section imports `dist/gradweaver.mjs` / `dist/gradweaver.cjs`, which is what the build produces.

## Commands

```sh
npm install         # dev tooling only: rollup, uglify-js, eslint (all devDependencies)
npm run build       # node ./src/build.js: bundle + minify src/index.js into dist/
npm test            # node ./tests/test.js: currently a no-op (file is empty)
npm run lint        # eslint ./src/**/*.js: currently FAILS, there is no eslint.config.js (ESLint 10 needs a flat config)
npm run uninstall   # node ./src/uninstall.js: currently a no-op (file is empty)
```

TypeScript is not a dependency. Check the declarations with `npx -p typescript tsc --noEmit src/index.d.ts` (plain `npx tsc` fetches the deprecated `tsc` package instead). No test runner is set up yet; native `node:test` would need no extra dependency.

## Code style

- JavaScript and TypeScript strings use double quotes (`"`). Use template literals only when interpolating (`${...}`); never use single quotes.
- Indent with 4 spaces, never tabs. This applies to JS, TS and JSON files, and to code examples in Markdown docs.

## Build

`src/build.js` runs Rollup on `src/index.js`, then minifies each bundle with UglifyJS:

- `dist/gradweaver.mjs`: ES module (UglifyJS `module: true`)
- `dist/gradweaver.cjs`: CommonJS (UglifyJS `toplevel: true`; keeps Rollup's `"use strict"`)
- a `.map` next to each, with paths relative to `dist/` and the source contents embedded

`dist/` is deleted and recreated on every build, and is gitignored. While `src/index.js` is empty, Rollup warns `Generated an empty chunk`.

Module format: library code in `src/` is bundled as ES modules, so use `import`/`export`. `src/build.js` itself is CommonJS (`require`) because `package.json` has no `"type"`. If `"type": "module"` is added later, rename it to `build.cjs` and update the `build` script.

## Architecture

The public API is a single namespaced object `gw` (default export; see the end of `src/index.d.ts`). No namespace is implemented yet. The empty `src/losses/` and `src/model/` folders suggest one `src/` subfolder per namespace, with `src/ops/` for shared tensor ops.

- **`backend`**: `backend.addResource({id?, protocol}): Promise<void>` registers a compute resource. `protocol` is a plain string; the README example uses `"js"` (CPU). WebGL/WebGPU are README goals with nothing declared for them yet.
- **`layers`**: `Layer` base class with `.connect(layer)` for graph wiring (Keras functional style, not sequential). Concrete layers: `Flatten({shape})`, `Dense({units, activation?, kernelInitializer?})`.
- **`initializers`**: `Initializer` base class; `HeNormal`.
- **`losses`** / **`metrics`**: `Loss` / `Metric` base classes; `MeanSquaredError`, `PSNR`. Instances are passed as arrays to `model.create()`.
- **`optimizers`**: `Optimizer` base class; `Adam({learningRate})`.
- **`data`**: `Tensor(Float32Array, shape)` and `Dataset(loader, {seed?, cacheMemory?, batch?, shuffle?})`. `loader` is an async function mapping one data definition to `{x: Tensor, y: Tensor}`. `.add(def)` registers a definition, and `.split(ratio)` returns a validation subset.
- **`model`**: `model.create({inputs, outputs, losses, metrics, lossWeights, optimizer, resources})` resolves to a `Model` with `fit(dataset, {epochs, validationData?, callbacks?: {onEpochEnd}})`, `evaluate(dataset)`, `predict(tensor)`, `export(callback)`.

Key design point: layers form a graph via `.connect()` rather than a sequential array, and `model.create` takes explicit `inputs`/`outputs` layer references. Models bind to backend resources by string id (the `resources` option), so tensor ops are meant to dispatch to whichever backend the model is bound to.

## Repo layout notes

- `docs/plans/` holds design plans. Read `core-architecture.md` (ops, kernels, compiler, compatibility, hardware-specific optimization) before implementing ops, layers or backends. `desktop-gpu-acceleration.md` covers the CUDA/ROCm/WebGPU backend strategy. `docs/plans/done/` is an empty placeholder (holds a `.gitkeep`). There is no docs site yet.
- `examples/` (repo root) is for runnable, beginner-facing example code; docs should link to it rather than duplicate it. It is currently empty (holds a `.gitkeep`).
- `dist/` is build output (gitignored).
