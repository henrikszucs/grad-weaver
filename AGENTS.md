# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

GradWeaver (formerly "WebDL") is a **planned** hardware-independent neural network library (CPU/WebGL/WebGPU backends, distributed training, Keras-like API, PyTorch export) — see `README.md` for the full target API. The repository is currently an early scaffold, not a working implementation:

- `src/index.d.ts` has complete hand-written TypeScript declarations for the target API (this is the closest thing to a spec besides the README).
- `src/index.js`, `src/build.js`, `src/uninstall.js`, and `tests/test.js` are all **empty files**.
- `src/losses/`, `src/model/`, `src/ops/` are **empty directories** with no source files yet.
- `package.json` metadata (author, repo URL) is still placeholder boilerplate.

When asked to implement functionality, treat `src/index.d.ts` and the README "Getting started" example as the source of truth for the public API shape (namespaces: `backend`, `layers`, `initializers`, `losses`, `metrics`, `optimizers`, `data`, `model`).

## Commands

```sh
npm run build       # node ./src/build.js — currently a no-op (file is empty)
npm test            # node ./tests/test.js — currently a no-op (file is empty)
npm run lint        # eslint ./src/**/*.js
npm run uninstall   # node ./src/uninstall.js — currently a no-op (file is empty)
```

There is no typecheck script yet; declarations can be checked ad hoc with `npx tsc --noEmit src/index.d.ts`. There is no single-test-runner convention yet since `tests/test.js` has no content — if you add tests, establish the runner (native `node:test` is referenced in `.github/prompts/plan-gradWeaverScaffoldingAndTypeDeclarations.prompt.md` as the intended approach).

## Architecture

The public API is a single namespaced object `gw` (default export of `src/gradweaver.mjs` per the README, re-exporting `src/index.js`), organized into these namespaces — each maps to a `src/` subfolder:

- **`backend`** — pluggable compute backend registry. `backend.addResource({id?, protocol})` registers a named `Resource`. `protocol` selects the compute target (`"js"` for CPU; WebGL/WebGPU are declared but deferred).
- **`layers`** — `Layer` base class with `.connect(other)` for graph wiring (Keras-functional-API style, not sequential). `Flatten`, `Dense` are the only concrete layers declared so far.
- **`initializers`** — weight initializers (`HeNormal`) passed into layer constructors (e.g. `kernelInitializer`).
- **`losses`** / **`metrics`** — `Loss`/`Metric` base classes, instantiated and passed as arrays into `model.create()`.
- **`optimizers`** — `Optimizer` base class; `Adam({learningRate})`.
- **`data`** — `Tensor(Float32Array, shape)` and `Dataset(generator, options)`. `Dataset` wraps an async generator function that resolves `{x: Tensor, y: Tensor}` per item; `.add(def)` registers a data definition, `.split(ratio)` derives a validation subset.
- **`model`** — `model.create({inputs, outputs, losses, metrics, lossWeights, optimizer, resources})` builds a `Model` from the layer graph. `Model` has `fit(dataset, {epochs, validationData, callbacks})`, `evaluate(dataset)`, `predict(tensor)`, `export(callback)`.

Key design point from the declarations: layers form a graph via `.connect()` rather than being passed as a sequential array, and `model.create` takes explicit `inputs`/`outputs` layer references (functional-API style). Models bind to backend resources by string id (the `resources` option), so `Tensor` ops are expected to dispatch to whichever backend a model/resource pair is bound to.

## Repo layout notes

- `docs/` is a Docsify site (`index.html` + `_sidebar.md` + markdown pages) — keep `docs/getting-started.md` in sync with the README's "Getting started" snippet if either changes.
