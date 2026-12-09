# AGENTS.md

Guidance for AI coding agents (such as Claude Code) working in this repository, and as useful to people. It holds what to know before changing anything: where things stand, the commands, the rules, and a map. How each part is built is in [docs/architecture/](docs/architecture/), one document per part.

## Where things stand

GradWeaver (formerly "WebDL") is a hardware-independent neural network library: a Keras-like API whose layers emit hardware-neutral ops into a graph, compiled per device. Every milestone of the core plan (`docs/plans/2026-11-27-core-architecture.md`) is implemented; its **Status** line, and the README's "Backends and platforms" tables, are where the state of things is kept: update them, not copies of them.

- Backends that exist: `"js"` (the CPU, the reference), `"wasm"` (the CPU in WebAssembly SIMD, bit for bit `"js"`'s), `"webgpu"`, `"webgl2"` and `"webgl"` (WebGL 2 and 1) and `"remote"` (another GradWeaver instance's resource). The others (`"cuda"`, `"rocm"`, `"oneapi"`, `"directx"`, `"vulkan"`, `"metal"`) are planned in `docs/plans/2026-11-27-desktop-gpu-acceleration.md`; `isAvailable()` resolves to false for them and `addResource()` rejects.
- Everything the declarations promise is implemented: no stub throws "is not implemented yet". A feature declared before it lands throws `notImplemented()` (`src/errors.js`) until it does, and is listed here. (Every compile option works: `kernels`, `fusion`, `rewrites`, `fallback` and `precision`; an unknown one is a `TypeError`.)

The documents, and what each is for:

| Where | What |
|---|---|
| `README.md` | For users: what works, the backends and platforms, installing, building |
| `src/index.d.ts`, `src/types/` | The public API's specification (see [Public API](#public-api)) |
| `docs/plans/` | Designs and the decisions behind them, each named after its day (`YYYY-MM-DD-name.md`, the date of its `**Date:**` line); the finished ones in `done/`, as their record, with the measurements behind each choice. Read the core plan before implementing ops, layers or backends |
| `docs/architecture/` | How each part is built: core, compiler and runtime, the CPU backends, WebGPU, models, the API as implemented, testing and tools; and the full source tree |
| `docs/website/` | The website for users: introduction, lessons in machine learning, documentation, demos, tools, news; a static progressive web app with beercss, whose `README.md` says how it is built, tried and deployed |
| `examples/README.md` | Every example, and the rules for writing one |
| `datasets/README.md`, `tests/bench/README.md` | The datasets (sources, licenses), and the benchmarks with their baselines |

## Commands

```sh
npm install         # the dev tools only (rollup, uglify-js, eslint, @stylistic/eslint-plugin, webgpu, playwright); not the datasets or Python
npm run dependency  # the datasets that are missing (about 370 MB the first time) and the Python environments in .venvs/; --datasets, --python, names (mnist iris, pytorch), --cpu, --python-path <path>, --check
npx playwright install chromium firefox webkit   # once: the browsers tests/browser*.test.js drive (Chromium, else Edge; each skipped without its browser)
npm run build       # node ./src/build/index.js: bundles and minifies src/index.js into dist/, and the website into dist/website/
npm test            # builds first, then node --test "tests/**/*.test.js" (10 minutes at most per test)
npm run test:wasm   # every test again with "wasm" as the CPU backend (preloads tests/on-wasm.js); does not build
npm run lint        # eslint . (config: eslint.config.mjs); npm run lint -- --fix fixes what it can
npm run bench       # builds first, then training speed per backend on the datasets (tests/bench/train.mjs)
npm run bench:compare  # builds first, then the same models in GradWeaver, PyTorch, TensorFlow and TensorFlow.js; --devices gpu, --threads 8, --baseline <file>
node tests/bench/kernels.mjs   # GPU time of single kernels at the shapes of cifar10-cnn; --kernels op=kernel compares variants
node tests/bench/cpu-attention.mjs   # CPU time of attention and its gradient on "js" and "wasm" at shakespeare's shapes and others; --threads 1,8, --backends
node tests/bench/attention-dropout.mjs   # the same with dropout: as its parts, fused (attentionDropout), without; --threads 1,8, --backends
node tests/bench/browser.mjs   # training speed in a browser (after npm run build): webgl2, webgl, webgl:bytes, webgpu, wasm
node tests/bench/browser-profile.mjs mnist-cnn   # where a WebGL step's time goes, per program (GPU timer queries); --serial
node tests/bench/browser-kernels.mjs   # GPU time of single WebGL kernels at mnist-cnn's shapes and shakespeare's; --kernels
node tests/bench/optimizers.mjs   # a training step of each benchmark with SGD, RMSprop and Adagrad beside its own (Adam); --backend, --threads 8, --runs 3
node tests/bench/quantized.mjs   # accuracy of trained models and of their int8 and int4 files (export quantize); --seeds 3; --finetune 2 (int8 and int4 plans, fine-tuned)
npm run uninstall   # removes every file git does not track (node_modules, datasets, .venvs, ...); lists them and asks first; --yes, --dry-run
npm run website     # serves docs/website/ at https://localhost:8443/ (self-signed); --trust/--untrust (Windows' store), --http, --port, --host 0.0.0.0, --cert/--key
```

- One test file: `node --test tests/kernels.test.js`; one test: add `--test-name-pattern="matmul"`. Run this way, nothing is built: `tests/dist.test.js` then tests the bundles in `dist/`, or skips.
- TypeScript is not a dependency. The declarations: `npx -p typescript tsc --noEmit src/index.d.ts` (plain `npx tsc` fetches a deprecated package). The examples against them: `npx -p typescript tsc --noEmit --allowJs --checkJs --noImplicitAny false --target esnext --module nodenext --lib esnext,dom examples/*/*.mjs examples/*/*/*.mjs examples/*/*/*/*.mjs examples/*/*/*/*.cjs`. Errors about Node built-ins (`node:fs`, `process`, `import.meta.filename`), `ws` and `electron` are expected (their type packages are not installed), and so are those in the two files that import `dist/gradweaver.mjs` by path (`browser-worker/worker.mjs`, `electron/renderer.mjs`); any other is a mismatch to fix.
- CI (`.github/workflows/ci.yml`, the list of what it runs) runs only when started by hand (GitHub's Actions tab, or `gh workflow run ci.yml --ref main`), not on pushes or pull requests: start it where a change needs it, and run the same checks locally otherwise. It does lint, the tests, the tests on `"wasm"`, the declarations, a rebuild compared with the committed `dist/` (a difference fails the run), and the examples that train in seconds, on Node 24, with the platform example on Bun and Deno too. It installs PyTorch on the CPU, Chromium, Firefox and WebKit, and Mesa's software Vulkan driver (lavapipe), so it runs the PyTorch tests, WebGPU on SwiftShader, WebGL in each browser and the WebGPU cases in Node; it sets `GRADWEAVER_STRICT`, under which a test fails where it would skip for one of these (see [Tests](#tests)). The Vulkan driver, Bun and Deno were added on 2026-12-08 and have yet to run there.

## Rules

### Code style

- Strings use double quotes (`"`), in JavaScript and TypeScript; template literals only when they interpolate (`${...}`); never single quotes.
- Indent with 4 spaces, never tabs: JS, TS, JSON, and code examples in Markdown.
- `npm run lint` enforces both for `.js`, `.mjs` and `.cjs` files (`switch` cases one level in), that no variable or import goes unused (`no-unused-vars`; arguments may: kernels and callbacks take fixed lists), and that no name is used without its import (`no-undef`; the platform globals the code uses are listed in `eslint.config.mjs`). TypeScript, JSON and Markdown are not linted: follow the rules there by hand.

### Build

`src/build/` (`index.js` runs it) builds two things. The library (`library.js`): Rollup on `src/index.js`, then UglifyJS: `dist/gradweaver.mjs` (ES module), `dist/gradweaver.cjs` (CommonJS, keeping `"use strict"`), and a `.map` next to each with the sources embedded. Only code reachable from `src/index.js` is bundled. It also writes the website's copy of the ES module, `docs/website/lib/gradweaver.mjs`, which the demos load (without the `sourceMappingURL` line, since the site has no maps). And the website (`website.js`): `docs/website/` as a static host serves it, smaller, in `dist/website/`: the site's modules bundled by Rollup (a chunk per demo) and minified by UglifyJS, its stylesheets as one, its pages without comments and indentation (`minify.js`; `<pre>` and the like stay as written), the service worker's `PRECACHE` listing the build's files, and of `vendor/` only what the site loads. `tests/website-build.test.js` checks it and opens it in each browser engine.

- `dist/` is committed, so that the repository works right after cloning: **rebuild with every change to `src/` or `docs/website/` and commit `dist/` with it** (`npm test` builds too). The build is reproducible, on every platform: it reads the sources with LF line ends whatever the checkout has, since the maps embed them (`tests/dist.test.js` fails on a carriage return), and CI rebuilds and fails if a bundle, a map, the built website or the website's copy differs. It replaces `dist/` only once the library and the website are both built. `.gitattributes` marks `dist/` as generated. The npm package holds only the library's four files (`"files"` in `package.json`).
- The package is `"type": "module"`: every `.js` file in `src/` and `tests/` is an ES module, with relative imports ending in `.js`. The library uses private class fields; check the build after adding newer syntax.
- UglifyJS inlines only functions without variables of their own (`inline: 2` in `src/build/library.js`, for the website's scripts too): one inlined with variables into a loop leaves `x = void 0` resets of `var`s, which WebKit's optimizing compiler got wrong (the "js" products gave NaN in WebKit); `tests/dist.test.js` fails on such a reset.
- The build shortens class names: nothing in `src/` may rely on the `constructor.name` of a built-in class. Built-in layers, losses and metrics set `static typeName`; errors set `this.name`. `tests/dist.test.js` trains through both bundles to catch this.

### Source shape

- Files are small and hold one concern each: mostly 50 to 200 lines, **none above 250** (but the declarations in `src/types/`, one namespace each), each starting with a comment that says what it holds. A file that passes about 250 lines is split by its sections; a new family of ops, kernels, shaders, layers or metrics gets a file of its own next to its siblings.
- A module that grew into several is a folder of the same name whose `index.js` is its surface: code outside imports that `index.js`, files inside import their siblings. Where an `index.js` registers things as it loads, or is a namespace's public surface, it cannot hand out the folder's helpers, and code outside imports the shared helper file itself: the op definitions' shape and rule helpers (`ops/definitions/conv.js`, `shape.js`, `linalg.js`, `composite/attention.js`), `ops/reference/util.js`, the `"js"` backend's thread and device helpers that `"wasm"` uses (`backend/js/threads/`, `cpu-device.js`) and its `kernels/reference.js`, the shader text helpers (`backend/webgl/glsl/`, `backend/webgpu/wgsl/`, a device's `textures.js`, a `shaders/pixels.js`), `core/tensor/device.js`, the channel and messages of `backend/remote/`, the model's internals that `precision/` builds on (`model/compile.js`, `checks.js`, `model.js`, `build/saved.js`, `file/format.js`), `layers/layer.js` and `losses/classes.js`. A new import of this kind names a helper file, never a file that registers.
- Some `index.js` files register things as they load (ops, reference kernels, backend kernels, dtypes): their import order is deliberate, not alphabetical. Keep it.
- **Every module loads on its own** (`tests/package.test.js`): a module that registers against ops (kernels, rewrite rules) imports the op definitions itself.
- `src/dependency.js`, `src/uninstall.js` and `src/serve.js` (with `src/website/`) import nothing from `node_modules/` (the second removes it).

### Public API

- `src/index.d.ts` is the source of truth for the API's shape: it assembles the namespaces, each one `export namespace <name> { ... }` block in `src/types/<name>.d.ts`, with shared types in `src/types/shared.d.ts`. Keep each namespace one block in one file (members at the top level of a file in `src/types/` cannot be named through the package), and `src/types/` in `package.json` `"files"`. The namespaces: `backend`, `data`, `dtypes`, `ops`, `activations`, `initializers`, `layers`, `losses`, `metrics`, `optimizers`, `model`, `compiler`, `precision`, `errors`; plus `gw.memory()` and `gw.version`.
- `src/index.js` exports every namespace, as the default export `gw` and as named exports (`tests/dist.test.js` lists them).
- The conventions, stated at the top of `src/index.d.ts`: every class is created with `new` and takes one options object; anything that touches a device returns a Promise; options have defaults where a sensible one exists; layers, losses, metrics and activations are written with the same op builder; tensors and models are freed with `dispose()` or `using`. Images are channels last (NHWC); a layer's `axis` counts the batch dimension as 0.
- When the declarations change, the README's "Getting started" and the examples change with them, in the same change.

### Correctness

- **The compiled step and the interpreter agree bit for bit on the CPU**: equal values for every dtype, -0 and NaN included (which NaN, its payload, is not promised). `"js"` and `"wasm"` give the same results for any number of threads. Any change to an op, a kernel, a simplification or the emitter keeps that; a simplification is added only if it is exact for NaN, -0 and every dtype. Tests compare with `assertSameValues` (`tests/helpers.js`). On a GPU, results agree within float32 precision.
- **Every op and kernel works for every dtype**: kernels allocate their result from the output dtype and never assume `Float32Array`; they get `output.data` to write into, not zeroed. 32-bit integers wrap (`Math.imul`, `wrapsAt32Bits`); packed dtypes are rounded by the interpreter after a kernel. Values inside the interpreter are never mutated.
- **A new op** needs a definition (`src/ops/definitions/`), a reference kernel (`src/ops/reference/`) or, for a composite op, a decomposition (which then is the reference: exactly one of the two), a `grad` rule or a decomposition to differentiate, and tests: its rules in `tests/graph.test.js`, its values in `tests/kernels.test.js`, a numerical gradient check in `tests/autodiff.test.js`, and its conformance cases in `tests/conformance/` (an element-wise op gets them made from its definition; `tests/conformance.test.js` fails for any other op without cases, or without a reason in `EXEMPT`). An element-wise op needs an entry in the emitters' `EXPRESSION` tables (`src/backend/js/expressions.js`, `src/backend/webgpu/wgsl/elementwise.js`, `src/backend/webgl/glsl/elementwise.js`), or it is not fused and does not run on a GPU; an op of a saved model needs an entry in the PyTorch export's `OPS` (`src/model/pytorch/ops.js`), or a decomposition. A `"js"` kernel of a composite op does its decomposition's arithmetic exactly.
- **Repeatable from a seed**: no `Math.random()` in the library; random numbers come from `src/core/random.js` (Philox), whose order is pinned by a test, and in a step from the op `randomUniform`.
- **Formats**: raise `GRAPH_FORMAT` (`src/core/graph/serialize.js`) or `MODEL_FORMAT` (`src/model/file/format.js`) when the meaning of saved data changes, and the backend interface version (`src/backend/interface.js`) when what a kernel sees of a device changes in a way that breaks kernels. An op whose meaning changes gets a new version, and its older one stays defined with an `upgrade` (`src/ops/registry.js`), so that models saved with it load.
- **Telling the user**: something worth telling about a model gets a code in `src/core/compiler/diagnostics.js` (listed in `DiagnosticCode`), not a `console.warn`.
- **A precision plan rounds values and never changes how an op calculates** (`src/precision/edit.js`); `suggest()` measures plans exactly because of it.

### Tests

- Tests are native `node:test`, grouped by module, and import internals from `src/`. `tests/extensions.test.js` uses only the public package, as a plugin does. `tests/tools.test.js` runs `npm run uninstall` only as a copy in a repository of its own in the temporary folder.
- **A fixed bug gets its test** in a `*-edge-cases.test.js` file or `tests/model-lifecycle.test.js`.
- GPU cases go into the file of their group in `tests/webgpu-cases/`, which runs in Node (`tests/webgpu-*.test.js`, a file per group) and in a browser (`tests/browser-webgpu.test.js`), and WebGL cases into `tests/webgl-cases/`, which runs only in a browser: keep both free of `node:` imports and of `using` declarations. The browser tests use Playwright's Chromium, or else Microsoft Edge, and Playwright's Firefox and WebKit (`tests/browser-engines.test.js`: every page, through `pageTest()` of `tests/browser-pages.js`). The conformance sweep (`tests/conformance/`) runs on the CPU in `tests/conformance.test.js` and on the GPUs from `tests/conformance/gpu.js`, held to the rules of `agreement.js`, on a page of its own (`tests/browser-conformance.test.js`, `tests/browser-engines-conformance.test.js`): a new op gets its cases there, not GPU cases of its own.
- Shared helpers: `tests/helpers.js` (comparing with the interpreter, `assertSameValues`, `untilWorkersCompute`, `CPU`, `cpuKernel`), and `tests/models.js` for models (`waveSamples`, `arrayDataset`, `exportBytes`), free of Node so that the GPU cases use it too; `tests/layer-models.js` for the layer tests (`chain`, `joined`, `predict`, `passes`: one step's training and inference passes in the interpreter, and `layerOn`: one layer of several inputs in the interpreter, its variables at hand); `tests/recurrent-reference.js` for the recurrent layers' (`referenceRecurrent`: the cells' equations in float64, step by step; `Given`, an initializer of given values; `numbers` from a seed); `tests/optimizer-steps.js` for the optimizers' (`updatesOf`: an optimizer's update of given variables, step after step on given gradients, in the interpreter and compiled; `updateHash`: its graph's hash).
- `npm run test:wasm` makes `"wasm"` the default CPU backend: a test that means "the CPU backend" names `CPU.name`, and one that names a product's, a convolution's, attention's, normalization's or a reduction's kernel uses `cpuKernel(op)` (`tests/helpers.js`). A test that wraps a device forwards what it does not override (a Proxy).
- What a machine lacks is skipped, not failed: a GPU, Chromium, PyTorch, a dataset; and a GPU device its probe refuses (`DeviceRefusedError`: WebKit's WebGL 1), whose cases skip with the refusal's message. On CI that would hide a broken setup, so it sets the environment variable `GRADWEAVER_STRICT`, under which a missing browser, WebGPU on SwiftShader, WebGL, `dist/` or PyTorch fails its tests (`tests/strict.js`: a new skip for something CI has goes through `skipOrFail()`); a GPU and a dataset stay skips, and so does a browser page registered with `optional: true`. Details in [docs/architecture/testing-and-tools.md](docs/architecture/testing-and-tools.md).
- The benchmarks (`tests/bench/`) are not part of `npm test`; they stay as they are, so that timings compare over time: a new one is added, not changed.

### What to update together

- A change of the declarations: the README's "Getting started", the examples, `docs/architecture/api.md`, the website's documentation (`docs/website/pages/docs/`).
- A backend or a milestone that lands: the core plan's Status line and milestone, the README's tables, the stubs above, the website's backend tables (`docs/website/pages/home.html`, `pages/docs/backends.html`).
- A public op, or a kernel that changes where one runs (a backend's first kernel for it, a dtype it leaves to the host): its row on the website's Ops pages (`docs/website/pages/docs/ops/`, one per family of ops), with a label for each backend that runs it otherwise: as its parts, or on the host.
- A built-in layer, loss, metric or optimizer, or a change to the ops one emits: its row on the website's Layers pages (`docs/website/pages/docs/layers/`, one per family of layers), or its Losses, Metrics or Optimizers page (`losses.html`, `metrics.html`, `optimizers.html` there), with a label for each backend that runs it otherwise.
- A page or subpage of the website: `DOCS` (or `LESSONS`, for a lesson) in `docs/website/js/routes.js`, or `NEWS` in `docs/website/js/news.js` for a post, and `PRECACHE` in `docs/website/sw.js` (`tests/website.test.js` checks them).
- Any change to `docs/website/`: `npm run build`, and `dist/website/` committed with it (CI compares it with a rebuild).
- A change to the library that changes what the website's programs print (the lessons' and the posts' `data-run` blocks): the output shown after each (`tests/website-programs.test.js` runs them and compares); a change worth telling users: a post in `NEWS` (release notes), but not before the library's first release: until then the news has no posts.
- A demo of the website, or the networks of the demos (`docs/website/js/demos/networks.js`): their weights trained again (`node src/website/demos/train.js <name>`), and `VERSION` in `docs/website/sw.js` raised, since the demos' data and weights are read from the saved copy first. `tests/website-demos.test.js` loads the shipped weights into the library as it is: a change to the model format that breaks them fails there.
- A part whose design changes: its document in `docs/architecture/`, and the plan it came from.
- An example: `examples/README.md`, the README of each category it belongs to, and `.github/workflows/ci.yml` if it trains in seconds on a CPU.

## Source map

Every file starts with a comment that says what it holds; [docs/architecture/README.md](docs/architecture/README.md) has the full tree, file by file.

```
src/
    index.js, index.d.ts    public entry, and the declarations (the spec); types/: one file per namespace
    errors.js, version.js   the error classes; the version
    build/, dependency.js, uninstall.js, serve.js      tools: npm run build (the library and the website), dependency, uninstall, website
    website/                the website's test server (static files over HTTPS, a self-signed certificate);
                            demos/: the scripts that make the demos' data and train their weights
    icons/                  the project icons (icon.svg, icon-256.png, origin.jpg)
    core/                   internals: dtype/ and packed/ (dtypes), tensor/, random.js, memory.js, naming.js,
                            graph/ (Graph, the op builder, shapes, the batch dimension, serialization),
                            compiler/ (autodiff, program building and simplification, lowering, rewrites,
                            fusion, placement, diagnostics), runtime/ (the interpreter, executable/: compiled
                            steps and their plans, variables/: variable stores)
    ops/                    op registry, definitions/ (composite/: ops defined by a decomposition), reference/
                            (the reference kernels), rewrites.js (built-in rewrite rules), define.js (ops.define)
    backend/                registry.js (gw.backend), kernels.js (kernel registry and selection), interface.js,
                            plugins.js (registerKernel); js/, wasm/, webgpu/, webgl/, remote/: the backends;
                            gpu/: what the GPU backends share
    model/                  Model (model.js), its runner and replicas, passes over datasets, several resources
                            (parallel.js), build/ (the model's graph), file/ (model.gw), pytorch/ (export),
                            remote/ (replicas on another instance), quantize.js, save.js, load.js
    precision/              gw.precision: plans, applying them, suggesting them
    layers/, losses/, metrics/, optimizers/, initializers/, activations/, dtypes/, data/, compiler/
                            the namespaces of the same names (compiler/: gw.compiler, the rewrite registry's API)
tests/                      *.test.js by module; helpers.js, models.js; webgpu-cases/, webgl-cases/; conformance/; browser/;
                            bench/ (not npm test)
examples/                   tutorials by category (getting-started/, image/, video/, nlp/, classification/, regression/)
datasets/                   the datasets' sources, readers and loaders (the files go to datasets/downloads/)
docs/                       plans/ (designs, done/ the finished ones), architecture/ (how each part is built),
                            website/ (the website: pages, its PWA shell, vendor/ beercss)
dist/                       the built library, and the built website (website/), committed
```

## Architecture in brief

- The public API is one namespaced object, `gw`. Layers form a graph through `.connect()` (Keras's functional style), and `model.create()` takes explicit `inputs` and `outputs`. Layers never compute: they emit hardware-neutral ops into one `Graph` that holds the training pass, the inference pass, the metric updates and the optimizer's update ([model.md](docs/architecture/model.md)).
- A model's graph is compiled per resource into steps (`Executable`): simplified, lowered (composite ops a backend has no kernel for become their decompositions), rewritten (patterns a backend runs as one op), fused (element-wise groups become generated loops or shaders), placed (on a GPU, work it cannot do exactly runs on the host), and planned (memory reused). `run()`, the interpreter, executes a graph node by node with the reference kernels: it is the reference every compiled step must agree with ([compiler-and-runtime.md](docs/architecture/compiler-and-runtime.md)).
- Dtypes are not a fixed list: native ones, packed ones of 1 to 32 bits (`int5`, `fp8_e4m3`, codebooks) and any `float…_e…m…`. A narrow trained weight keeps a master in float32 ([core.md](docs/architecture/core.md)).
- The batch dimension is a symbol (`BATCH`), which `reshape` may merge with the dimensions behind it; kernels see concrete shapes.
- Models bind to resources by id; on several, the batch is split among them and the primary updates the weights ([model.md](docs/architecture/model.md)). The backends: [cpu-backends.md](docs/architecture/cpu-backends.md), [webgpu.md](docs/architecture/webgpu.md); the public namespaces as implemented: [api.md](docs/architecture/api.md).
