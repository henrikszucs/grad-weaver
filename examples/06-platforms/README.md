# GradWeaver on different platforms

The model code is the same everywhere. Every example here runs [shared/demo.mjs](shared/demo.mjs), in which a small network learns which points of a square lie inside a circle. From platform to platform only two things change: how GradWeaver is loaded, and which backend it trains on.

GradWeaver's GPU backends (WebGPU, WebGL, CUDA, ROCm) are not implemented yet. Each example checks what its platform offers and uses the fastest backend GradWeaver has there. For now that is always the CPU (`"js"`); once the GPU backends exist, the same examples will use them without any change.

Build the library first: `npm run build`.

| Platform | Folder | Run | GradWeaver is loaded with | Backends it tries |
|---|---|---|---|---|
| Node.js, ES modules | [node/](node/main.mjs) | `node examples/06-platforms/node/main.mjs` | `import` | `"auto"` |
| Node.js, CommonJS | [node/](node/main.cjs) | `node examples/06-platforms/node/main.cjs` | `require()` | `"auto"` |
| Bun | [node/](node/main.mjs) | `bun examples/06-platforms/node/main.mjs` | `import` | `"auto"` |
| Deno | [deno/](deno/main.mjs) | `deno run main.mjs`, in that folder | `import`, mapped in `deno.json` | `"auto"` |
| Browser with WebGPU | [browser-webgpu/](browser-webgpu/main.mjs) | the server below | an import map | WebGPU, WebGL, CPU |
| Browser with WebGL only | [browser-webgl/](browser-webgl/main.mjs) | the server below | an import map | WebGL, CPU |
| Browser, in a Web Worker | [browser-worker/](browser-worker/worker.mjs) | the server below | the file's path (workers ignore import maps) | `"auto"` |
| Electron | [electron/](electron/main.mjs) | `npx electron examples/06-platforms/electron/main.mjs` | the file's path (strict content security policy) | `"auto"` |

`"auto"` picks the fastest backend that is available: `"cuda"` or `"rocm"`, then `"webgpu"`, `"webgl"`, `"js"`.

## The browser examples

Browsers run module scripts and workers only from pages served over HTTP, and WebGPU only in a secure context, which `localhost` is. [serve.mjs](serve.mjs) is a small server for this repository's `dist/` and `examples/` folders:

```sh
npm run build
node examples/06-platforms/serve.mjs
```

It prints the address of each browser example. Any other static server works too, if it serves the repository's root folder.
