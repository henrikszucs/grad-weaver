// Deno. Needs no permissions: GradWeaver reads no files, environment or network by itself.
//
// Run it in this folder (so that Deno finds deno.json):
//          deno run main.mjs
//
// deno.json maps "gradweaver" to this repository's build. In your own project, map it to the
// npm package instead:  { "imports": { "gradweaver": "npm:gradweaver" } }

import gw from "gradweaver";
import { mapAsText, trainCircle } from "../shared/demo.mjs";

// Deno has WebGPU built in, so GradWeaver's "webgpu" backend needs nothing more here: "auto"
// picks it if Deno finds a GPU, and the CPU ("wasm", in WebAssembly) otherwise. With
// --allow-ffi, "auto" takes "vulkan" first on an NVIDIA GPU, through Deno's FFI.
console.log(`WebGPU in this Deno: ${navigator.gpu ? "yes" : "no"}`);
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

await gw.backend.removeResource(resource);
