# Plan: A build for browsers, without the desktop backends

**Status:** done (2026-12-28): every step, and CI's run #125 on `e8a717a3`, all 19 jobs passed (43 minutes). What waits for its release, 0.2.0 (0.1.1 until the owner's change of 2026-12-28, after 0.1.0 was out), is in [the first release](../2026-12-14-first-release.md#what-the-owner-runs): its news post names the two builds, and the CDNs' bare URLs are tried. The owner asked for it on 2026-12-28: a build that holds only the code a browser runs, to distribute to browsers, the same as the normal build but without the desktop backends. What it would save is measured ([below](#what-it-saves)). The owner answered [open question 1](#open-questions) the same day: it goes into 0.1.1 (0.2.0 since: there is no 0.1.1), with everything else `dev` holds after the commit 0.1.0 is cut from ([the first release](../2026-12-14-first-release.md#what-the-owner-runs)). The [decisions](#decisions) stand as proposed until the owner changes them. Done (2026-12-28): step 1, the seam (`c62527f0`); step 2, the build (`5be19fb0`: the browser bundle has 1,261,014 bytes, the full ES module 1,507,880, and the website loads it); step 3, the package (`f759e9d8`: `exports` gives the browser build where `"browser"` is a condition and as `gradweaver/browser`, `tests/package/browser-build.test.js`; its tarball has the plan's 26 files, each equal to git's; installed into an empty project, it resolves as [the table](#the-package) says, and TypeScript 7.1 with `--strict` and `nodenext` takes the declarations through `gradweaver/browser`; and, as the owner answered [open question 2](#open-questions), an `unpkg` field naming the browser build); step 4, the browsers (`fadbbcd1`: the threads and remote pages on the browser build, the bundle case on both builds, all passing in Chromium, Firefox and WebKit, with the website; the demos give the library's download as 1.3 MB, where they said 0.8); step 5, the documents and examples (the README, AGENTS.md, `docs/architecture/`, the website's pages, the examples that run in a page, and `BackendName`'s comment; lint, the declarations and the examples against them pass). `GRADWEAVER_STRICT=1 npm run test:all` passed on Node 26 (`f0438510`: 7,093 tests in every category, the `vulkan` and `cuda` ones on the RTX 3090, none failed; its skips the known ones). The owner said to push the commits and run CI (2026-12-28): run #125 passed on `e8a717a3`, the `unpkg` field's commit.
**Date:** 2026-12-28
**Related:** [the first release](../2026-12-14-first-release.md) (the package and its checks, which this changes: [open question 1](#open-questions)), [the Vulkan backend](../2026-12-15-vulkan-backend.md) and [the CUDA backend](../2026-12-15-cuda-backend.md) (what the browser build leaves out), [the WebAssembly backend](2026-11-30-webassembly-backend.md) (the CPU's threads, which start on the bundle's own file), [the model formats](2026-12-12-model-formats.md) (`src/formats/load.js`, the seam for loading the codecs on demand: [not in this plan](#not-in-this-plan)).

## Goal

A second build of the library, for browsers: the same API, the same results and every backend a browser can run (`"webgpu"`, `"webgl2"`, `"webgl"`, `"wasm"`, `"js"` and `"remote"`), without the code no browser can run: the desktop backends `"vulkan"` and `"cuda"`, which reach a GPU's driver through the FFI of Node.js, Deno and Bun. A page then downloads about 16% less ([below](#what-it-saves)), a bundler that builds for browsers takes the browser build without being told, and the website loads it.

**Done when** `npm run build` writes `dist/gradweaver.browser.mjs` and its map, the same bytes on every platform, holding no module of the desktop backends; a model trains through it in Chromium, Firefox and WebKit, and in Node.js; the package gives it to bundlers that build for browsers, and as `gradweaver/browser` to anyone who names it; the website loads it; and the documents say which file is for which runtime.

## What exists

- **The build** (`src/build/library.js`): one Rollup pass over `src/index.js`, generated twice, as an ES module (`dist/gradweaver.mjs`) and as CommonJS (`dist/gradweaver.cjs`), each minified by UglifyJS (`inline: 2`) with a map that embeds the sources, read with LF line ends. It is reproducible, and CI fails where a rebuild differs from the committed `dist/`. The website's copy (`docs/website/lib/gradweaver.mjs`) is the ES module without its map's line.
- **The desktop backends are reached from one place**: `src/backend/registry.js` imports `cuda/index.js` and `vulkan/index.js` and lists them first in `BACKENDS`, in `"auto"`'s order: `"cuda"`, `"vulkan"`, `"webgpu"`, `"webgl2"`, `"webgl"`, `"wasm"`, `"js"`, then `"remote"`. Nothing else in the library imports from their folders (the tools `src/features/` and `src/dependency/probes.js` do, outside the bundle). Their FFI (`src/backend/gpu/ffi.js`) is opened through `process.getBuiltinModule("node:ffi")`, `Deno.dlopen` and `bun:ffi`, which no bundler follows and no browser has. So the full bundle runs in browsers today, with those two backends not available there; the browser tests load it (`tests/browser/pages/run-cases.js`).
- **Node.js's branches in shared code** are checks at run time. They are small, and they load nothing in a browser. The CPU's threads take `worker_threads` through `process.getBuiltinModule`, or through a dynamic import whose name is put together at run time (`src/backend/cpu/threads/`). `"webgpu"` loads the `webgpu` package (Dawn) the same way (`src/backend/webgpu/adapters.js`). The threads' workers start on the bundle's own file (`import.meta.url`), or on `workerUrl`.
- **What loads a bundle**:
    - the website's demos and tools (`lib/gradweaver.mjs`);
    - the browser examples, through an import map to `/dist/gradweaver.mjs` (`browser-webgpu`, `browser-webgl`, `video/live-filter`), or by path (`browser-worker/worker.mjs`, Electron's `renderer.mjs`);
    - the browser test pages, for their short checks of the bundle (`run-cases.js`'s bundle case, `threads.js`, `remote.js` and `remote-worker.js`); their cases run from the sources;
    - the browser benchmarks (`tests/bench/browser/`).
- **The package**: `exports["."]` has `types`, `import` and `require`. `"files"` takes `dist/gradweaver.*`, so a new `dist/gradweaver.browser.mjs` is in it without a change.
- **Plugins' kernels** are refused for a backend the registry does not list: `registerKernel()` checks `kernelBackends()`. A browser build without the names `"vulkan"` and `"cuda"` would therefore refuse a plugin's kernel for them that the full build takes.

## What it saves

Measured on 2026-12-28 at `98641ea8`, with the build's own Rollup and UglifyJS options and the two backend modules replaced by stand-ins of a few lines (a script outside the repository). gzip is at level 9 and Brotli at quality 11, as a server or a CDN would send them:

| Bundle (ES module, minified) | Modules | Bytes | gzip | Brotli |
| --- | ---: | ---: | ---: | ---: |
| Full, as built today | 793 | 1,507,820 | 480,131 | 393,835 |
| Without `"vulkan"` and `"cuda"` | 689 | 1,260,874 (−16.4%) | 401,985 (−16.3%) | 331,910 (−15.7%) |

Of the code Rollup renders for the full bundle, before minifying, `"vulkan"` is 10.2% (including its compiler of WGSL into SPIR-V), `"cuda"` 4.2% (including its PTX writer), and their FFI 0.3%. What stays is what a browser runs. As shares of the browser bundle's rendered code: the model 27%, `"webgpu"` 14%, the WebGL backends 10%, `"wasm"` 6%, and the rest. A larger saving would come from loading parts on demand ([not in this plan](#not-in-this-plan)), not from leaving out more.

## Design

### The seam

- **`src/backend/desktop.js`** exports `cuda` and `vulkan`, the two backend modules. The registry takes them from there, imported where it imported `cuda/index.js`, and lists them as it does now.
- **`src/backend/desktop-stand-ins.js`** exports stand-ins under the same names. The browser build puts this module in `desktop.js`'s place. Each stand-in has:
    - its backend's name and the interface version (`INTERFACE_VERSION`);
    - `isAvailable()`, which is false, for `"auto"` too, so `"auto"` passes over it;
    - `listDevices()`, which is empty;
    - `createDevice()`, which throws;
    - `absent`: the text that says which build has the backend.

    The registry's refusal in `addResource()` uses a backend's `absent` where it has one:

    ```text
    Backend "cuda" is not in the browser build of GradWeaver (dist/gradweaver.browser.mjs): the full build, dist/gradweaver.mjs, has it, in Node.js 26.9 or later, Deno and Bun.
    ```

    Because the names stay, a plugin's kernel for `"vulkan"` registers in both builds (and never runs in this one), and one set of declarations serves both builds.

### The build

- **A second Rollup pass** in `src/build/library.js`, over the same entry, adds a plugin of a few lines (as `lineEnds` is). Its `resolveId` gives `src/backend/desktop-stand-ins.js` wherever an import resolves to `src/backend/desktop.js`. It compares the two as paths relative to the repository's root, so that the case of a drive letter on Windows does not matter. The result is minified with the ES module's options into `dist/gradweaver.browser.mjs` and its map; the map's sources name the stand-ins, the file that was bundled. The build takes about one more second of Rollup and one more minification.
- **The website's copy** is made from the browser bundle (`websiteCopy()`). Its name, `lib/gradweaver.mjs`, stays, so the site's pages, import maps and service worker do not change.
- **CI's comparison** of the rebuild with the committed files is `git diff --exit-code -- dist/ docs/website/lib/`. That passes over a file the build writes and git does not track, so a browser bundle that was never committed would pass. The comparison also fails where `git status --porcelain -- dist/ docs/website/lib/` lists anything.

### The package

```json
"exports": {
    ".": {
        "types": "./src/index.d.ts",
        "browser": "./dist/gradweaver.browser.mjs",
        "import": "./dist/gradweaver.mjs",
        "require": "./dist/gradweaver.cjs"
    },
    "./browser": {
        "types": "./src/index.d.ts",
        "default": "./dist/gradweaver.browser.mjs"
    }
}
```

A resolver takes the first entry whose condition it sets, so `"browser"` comes before `"import"`. Who gets which build:

| Where | Build |
| --- | --- |
| Node.js, Deno and Bun (`import`, `require`, `npm:`), and bundlers that build for them | Full, as today: none of them sets `"browser"` |
| A bundler that builds for browsers (webpack, Vite, esbuild and Parcel set `"browser"` there, Rollup's `node-resolve` with `browser: true`) | Browser, without being told |
| A page without a bundler: an import map to the file, or a CDN by the file's path | Browser, by its path |
| `import "gradweaver/browser"`, anywhere | Browser |
| The website | Browser, as `lib/gradweaver.mjs` |

There is no top-level `"browser"` field: older tools (Browserify) read it as a CommonJS file in `main`'s place.

## Steps

Each step ends with its tests, the documents it touches, and a rebuilt `dist/` committed with it.

1. **The seam.**
    - `desktop.js` and `desktop-stand-ins.js`; the registry takes the backends from the first and uses `absent` in its refusal.
    - `COVERS` (`tests/categories.js`) also runs `package` for the two files, since what they change shows only in the bundle.
    - Tests (`tests/unit/backends/desktop-stand-ins.test.js`):
        - the stand-ins have the real modules' names and interface version, so that a third desktop backend or a raised interface version fails here until the stand-ins follow;
        - none is available, with or without `auto`;
        - `listDevices()` is empty;
        - `createDevice()` throws the message above.

    **Done when** `npm test` passes and the registry lists the same backends in the same order.
2. **The build.** The second pass, the file and its map, the website's copy made from it, and CI's check of untracked files.
    - `tests/unit/tools/build.test.js`: the browser pass bundles no module of `src/backend/vulkan/`, `src/backend/cuda/` or `src/backend/gpu/ffi.js`, and the full pass does.
    - `tests/package/dist.test.js`, for the browser bundle:
        - it trains a model in Node.js on `"js"` and `"wasm"`, on one thread and on three, as the other two bundles do, and its exports are theirs;
        - its map's sources name no file of those folders, and its text holds no `node:ffi` or `bun:ffi`;
        - it is smaller than the full ES module;
        - `isAvailable("vulkan")` is false, and `addResource({ "backend": "cuda" })` refuses with the message above;
        - `registerKernel()` takes a kernel for `"cuda"`;
        - it has no `= void 0` resets, and no carriage return, in itself or in the sources its map embeds.
    - `tests/website/website-demos.test.js`: the site's copy is the browser bundle without its map's line.

    **Done when** `npm run build` writes the library's six files, the same bytes twice in a row, and those tests pass.
3. **The package.** `exports` as above.
    - Tests (`tests/package/dist.test.js`), in child processes: Node.js with `--conditions=browser` resolves `gradweaver` to the browser bundle, and without it to the full one; `gradweaver/browser` resolves to the browser bundle; `require("gradweaver")` is unchanged.
    - The package from its tarball (`npm pack`): 26 files, each equal to git's. Installed into an empty project, `gradweaver/browser` and `--conditions=browser` give the browser build, and TypeScript (`--strict`, `nodenext`) takes its types through `gradweaver/browser`.
    - The CDNs' short URLs ([open question 2](#open-questions)), as the owner decides, checked against each CDN's documentation.

    **Done when** these pass.
4. **Browsers.**
    - The pages' checks of the bundle run on the browser build:
        - `threads.js`: its threads start on the browser bundle's own file; `workerUrl`.
        - `remote.js`: the page runs the browser build, and its worker, `remote-worker.js`, the full one, so that the two builds share a resource.
        - `run-cases.js`: its bundle case runs on both builds, since the full build keeps running in browsers for those who load it there.
    - The demos' note of the library's size (`docs/website/js/demos/library.js` says "about 0.8 MB", where the copy is 1.5 MB today) gives the browser bundle's size.
    - The browser benchmarks stay on `dist/gradweaver.mjs`, as benchmarks stay as they are; the kernels are the same in both builds.

    **Done when** the `browser` and `website` categories pass in Chromium, Firefox and WebKit.
5. **The documents and examples** (AGENTS.md, "What to update together"):
    - The README: "Installation" (which file for which runtime; bundlers take the browser build by themselves; `gradweaver/browser`), "Backends and platforms" (which build has which backend), "Building from source".
    - AGENTS.md: "Build" (the third bundle, and six files of the library in the package), the source map (`backend/desktop.js`), and the note in "Commands" on the examples' types, which names the two files that import a bundle by path.
    - `docs/architecture/`: the tree in `README.md`, `api.md` (`gw.backend` in the browser build), `testing-and-tools.md` (the build and the package's `exports`), and `backend-features.md` (its capability table: which build has each backend).
    - The website: "Getting started" (installing, the import map), the lesson "Deploying", the backends page, and the website's README ("The build").
    - The examples whose code runs in a page: the import maps of `browser-webgpu`, `browser-webgl` and `video/live-filter`; `browser-worker`'s worker; Electron's renderer, whose page has no Node.js (context isolation and the sandbox); and `examples/README.md`.
    - 0.1.1's news post (0.2.0's since, [open question 1](#open-questions)), its release notes, is written when 0.1.1 is published ([open question 1](#open-questions)): it names the two builds.

    **Done when** `npm run test:all` passes, with lint, the declarations, the examples checked against them, and a CI run on the commit.

## Decisions

Proposed, for the owner to confirm or change:

1. **Only the desktop backends are left out**: `"vulkan"`, `"cuda"` and their FFI, which no browser can run and which weigh 16% of the bundle. Node.js's branches in shared code stay. They are small, and they load nothing in a browser. They keep the bundle running in Node.js, where its tests run it, and in test runners that resolve `"browser"` in Node.js (the jsdom environments of Jest and Vitest).
2. **The names stay, as stand-ins.** That keeps one set of declarations, lets plugins' kernels register in both builds, and gives a refusal that names the build that has the backend, rather than "unknown backend".
3. **An ES module only**, `dist/gradweaver.browser.mjs`: browsers and their bundlers take ES modules. There is no CommonJS version, and no script with a global `gw`. Such a script would need another way to start the CPU's threads: they start module workers on the bundle's own file (`import.meta.url`), which a classic script lacks.
4. **The package hands the browser build to browsers by itself**: `"browser"` first in `exports["."]`, and `gradweaver/browser` for anyone who names it.
5. **The website loads the browser build. The full build keeps running in browsers**, as it does today, for those who load it there, and the browser benchmarks stay on it.

## Open questions

1. **In 0.1.0, or after it?** It changes the package (two files, the `"browser"` condition), so [the release's checks](../2026-12-14-first-release.md#what-the-owner-runs) run again on it. Proposed: in 0.1.0, if it lands within a day or two. Those checks run again anyway for the 16 commits on `dev` since `6ee77bd3`. And nobody has installed the package yet, so its entry points change before anyone depends on them. If the owner would rather publish at once (the release's step 5, the name, is pressing), the package goes out first and this goes into 0.1.1.
    - **Answered (the owner, 2026-12-28): 0.1.1**, together with what else `dev` holds after `53f2234a`, the commit 0.1.0 is cut from (the speed work of [the gaps left on the desktop](2026-12-26-desktop-gaps-left.md)). **Changed (the owner, 2026-12-28, after 0.1.0 was out): there is no 0.1.1;** it goes into 0.2.0, the version the sprint ends with ([the first release](../2026-12-14-first-release.md#what-was-published-2026-12-28)).
2. **The CDNs' short URLs.** jsDelivr and unpkg serve a file of the package by its path. For the package's bare URL they serve the file that their own field names (`jsdelivr`, `unpkg`), else `main`: today the CommonJS bundle, which a page cannot import. Proposed: both fields name the browser build, checked against each CDN's documentation in step 3.
    - **What their documentation says (checked in step 3, 2026-12-28):**
        - **jsDelivr** ([its README](https://github.com/jsdelivr/jsdelivr#readme), "Configuring a default file in package.json") takes the first of `jsdelivr`, `browser`, `umd:main`, `exports` and `main`. It resolves `exports["."]` "with the `umd`, `browser`, and `production` conditions enabled", and "only targets selected through `umd` or `browser` take priority over `main`". With step 3's `exports`, its bare URL serves the browser build without a field of its own. The default file "is always minified", by jsDelivr if no `.min.js` is beside it, so the browser build is minified a second time. Its `+esm` endpoint is not documented.
        - **unpkg** ([its guide to loading files](https://unpkg.com/guides/loading-files.md)) takes "the `exports` field first (including subpaths and conditions such as `?conditions=react-server`), then `main`", and a package "can choose its UNPKG default with the `unpkg` field or the `unpkg` export condition". The guide does not say which conditions it sets by default, so whether its bare URL gives the browser build, the full ES module or the CommonJS bundle is not documented. An `unpkg` field naming the browser build settles it.
    - **Proposed now:** only the `unpkg` field, naming `./dist/gradweaver.browser.mjs`. jsDelivr needs nothing.
    - **Answered (the owner, 2026-12-28): the `unpkg` field**, naming the browser build (`tests/package/browser-build.test.js` checks it). Both CDNs' bare URLs are to be tried once 0.1.1 (0.2.0 since) is published.

## Risks

- **The bundle left out of git**: CI's comparison sees no untracked file today. Step 2 fixes that before the file exists.
- **Desktop code back in the browser bundle**, through a helper of `"webgpu"` moved into `vulkan/`, or an import of the FFI from shared code: the browser bundle's map then names such a file, and `tests/package/dist.test.js` fails.
- **The stand-ins fall behind the real modules** (a third desktop backend, an interface version raised): step 1's test fails until they follow.
- **The order the registry's imports load in** is deliberate (AGENTS.md). `desktop.js` takes `cuda/index.js`'s place and imports `cuda` before `vulkan`. So `vulkan/index.js` loads before the modules of `"wasm"` and `"remote"`, where today it loads after them. Kernels register per backend, so nothing should depend on that order; the full run of every category in step 5 is what shows it.
- **`"browser"` resolved where there is no browser**:
    - a test runner's jsdom environment gets the browser build in Node.js, which runs there without `"vulkan"` and `"cuda"` (decision 1);
    - a bundler that resolves a `require()` for a browser gets the ES module, which bundlers take.
- **Two copies of the library in one application**, when one import resolves to each build: two registries, neither of which knows the other's resources. The same happens with the ES module and the CommonJS bundle today.

## Not in this plan

- **Loading parts on demand.** In the browser bundle, two groups make up about 15% of its rendered code:
    - the importers and exporters of other tools' files: ONNX 5.0%, Keras 2.4%, PyTorch's export and files 2.4%, and `importWeights()`, safetensors, TensorFlow.js and NumPy together 1.6%;
    - the codecs of `src/formats/`, 3.5%.

    Loading them when first used, through the seam that `src/formats/load.js` was made for (`inlineDynamicImports` in `src/build/library.js`), would serve both builds. But it makes the library several files, which every way of loading it (import maps, the website's precache, `workerUrl`) must follow: a plan of its own.
- A CommonJS or classic-script browser build; builds of one backend (`"webgpu"` alone, the CPU alone); and a build for Node.js without the WebGL backends (8% of the full bundle, which never run there).
- Taking Node.js's branches out of shared code (decision 1).
