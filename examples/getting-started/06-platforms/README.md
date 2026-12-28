# GradWeaver on different platforms

The model code is the same everywhere. Every example here runs [shared/demo.mjs](shared/demo.mjs), in which a small network learns which points of a square lie inside a circle. From platform to platform only two things change: how GradWeaver is loaded, and which backend it trains on.

Of GradWeaver's GPU backends, WebGPU (`"webgpu"`), WebGL 2 (`"webgl2"`), WebGL 1 (`"webgl"`) Vulkan (`"vulkan"`, in Node.js 26.9 or later, Deno with `--allow-ffi` and Bun, on Windows and Linux) and CUDA (`"cuda"`, NVIDIA's GPUs in Node.js 26.9 or later, on Windows and Linux) exist; ROCm, oneAPI, DirectX and Metal are not (see the main README's [Backends and platforms](../../../README.md#backends-and-platforms)). Each example checks what its platform offers and uses the fastest backend GradWeaver has there: on an NVIDIA GPU in Node, Bun or Deno (with `--allow-ffi`), CUDA (or Vulkan, where NVIDIA's driver is older than CUDA 13's), else WebGPU where the platform has it (browsers and Deno have it built in; Node needs the `webgpu` package, which this repository installs as a dev dependency), in a browser without it WebGL, otherwise the CPU (`"wasm"`, in WebAssembly, or `"js"` where WebAssembly cannot run).

The network in these examples is tiny, so the CPU trains it faster than a GPU, which also compiles its kernels when they are first used. The examples show where a model runs, not how fast a GPU is.

The built library in `dist/` is committed; rebuild it with `npm run build` after changing `src/`. Node.js, Bun and Deno load its full build (`dist/gradweaver.mjs`, or `dist/gradweaver.cjs` through `require()`). The browser examples and Electron's window load the browser build (`dist/gradweaver.browser.mjs`): the same library without `"vulkan"` and `"cuda"`, which no browser can run.

| Platform | Folder | Run | GradWeaver is loaded with | Backends it tries |
|---|---|---|---|---|
| Node.js, ES modules | [node/](node/main.mjs) | `node examples/getting-started/06-platforms/node/main.mjs` | `import` | `"auto"` |
| Node.js, CommonJS | [node/](node/main.cjs) | `node examples/getting-started/06-platforms/node/main.cjs` | `require()` | `"auto"` |
| Bun | [node/](node/main.mjs) | `bun examples/getting-started/06-platforms/node/main.mjs` | `import` | `"auto"` |
| Deno | [deno/](deno/main.mjs) | `deno run main.mjs`, in that folder | `import`, mapped in `deno.json` | `"auto"` |
| Browser with WebGPU | [browser-webgpu/](browser-webgpu/main.mjs) | the server below | an import map | WebGPU, WebGL 2, WebGL 1, CPU |
| Browser with WebGL only | [browser-webgl/](browser-webgl/main.mjs) | the server below | an import map | WebGL 2, WebGL 1, CPU |
| Browser, in a Web Worker | [browser-worker/](browser-worker/worker.mjs) | the server below | the file's path (workers ignore import maps) | `"auto"` |
| Electron | [electron/](electron/main.mjs) | `npx electron examples/getting-started/06-platforms/electron/main.mjs` | the file's path (strict content security policy) | `"auto"` |

`"auto"` picks the fastest backend that is available: `"cuda"` (on NVIDIA's GPUs), `"vulkan"` (on NVIDIA's GPUs), `"webgpu"`, `"webgl2"`, `"webgl"`, `"wasm"`, `"js"`.

## The browser examples

Browsers run module scripts and workers only from pages served over HTTP, and WebGPU only in a secure context, which `localhost` is. [serve.mjs](serve.mjs) is a small server for this repository's `dist/` and `examples/` folders:

```sh
node examples/getting-started/06-platforms/serve.mjs
```

It prints the address of each browser example. Any other static server works too, if it serves the repository's root folder.
