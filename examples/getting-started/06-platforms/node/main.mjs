// Node.js, with ES modules (`import`). Also runs unchanged in Bun.
//
// Run it:  node examples/getting-started/06-platforms/node/main.mjs
//          (Bun: bun examples/getting-started/06-platforms/node/main.mjs)
//
// In your own project: npm install gradweaver (Node 24 or newer).

import gw from "gradweaver";
import { mapAsText, trainCircle } from "../shared/demo.mjs";

// "auto" picks the fastest backend this machine has. In Node 26.9 or later (or Bun) on an NVIDIA
// GPU that is Vulkan ("vulkan", reached through node:ffi, for which Node prints an
// ExperimentalWarning, or Bun's FFI); else WebGPU if the "webgpu" package is installed (npm
// install webgpu) and the machine has a GPU; and otherwise the CPU, in WebAssembly ("wasm"; "js",
// in plain JavaScript, is always there). The planned native GPU backend "cuda" will come first
// once it exists.
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);

const result = await trainCircle(gw, {
    resource,
    "onEpoch": (epoch, loss) => {
        if (epoch % 5 === 4) {
            console.log(`epoch ${epoch + 1}: loss ${loss.toFixed(4)}`);
        }
    }
});

console.log(mapAsText(result.map));
console.log(`accuracy ${(result.accuracy * 100).toFixed(1)}%, trained in ${result.seconds.toFixed(2)} s`);

// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
