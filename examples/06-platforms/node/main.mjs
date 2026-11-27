// Node.js, with ES modules (`import`). Also runs unchanged in Bun.
//
// Run it:  npm run build && node examples/06-platforms/node/main.mjs
//          (Bun: bun examples/06-platforms/node/main.mjs)
//
// In your own project: npm install gradweaver (Node 24 or newer).

import gw from "gradweaver";
import { mapAsText, trainCircle } from "../shared/demo.mjs";

// "auto" picks the fastest backend this machine has. In Node that will be a native GPU backend
// ("cuda", "rocm") or WebGPU through the "webgpu" package, once they exist. Today it is the
// CPU ("js"), which is always there.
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
