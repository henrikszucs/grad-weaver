// The browser, with WebGPU: the fastest backend a browser can offer. Falls back to WebGL 2, then
// WebGL 1, then the CPU.
//
// Run it:  npm run build && node examples/getting-started/06-platforms/serve.mjs
//          then open http://localhost:8080/examples/getting-started/06-platforms/browser-webgpu/
//
// GradWeaver's WebGL backends ("webgl2", "webgl") are not implemented yet, so for now a browser
// without WebGPU trains on the CPU ("js"). This page will use WebGL without any change once they
// exist.

import gw from "gradweaver";
import { trainCircle } from "../shared/demo.mjs";
import { drawMap, log, showErrors } from "../shared/page.mjs";

showErrors();

// What the browser offers. navigator.gpu alone does not promise a GPU; an adapter does.
const adapter = await navigator.gpu?.requestAdapter();
log(`WebGPU in this browser: ${adapter ? "yes" : "no"}`);

// The backends this page can use, fastest first. isAvailable() is true if the browser supports
// the backend and GradWeaver has it. { "backend": "auto" } makes the same choice; this spells
// it out.
let backend = "js";
for (const candidate of ["webgpu", "webgl2", "webgl", "wasm"]) {
    if (await gw.backend.isAvailable(candidate)) {
        backend = candidate;
        break;
    }
}
const resource = await gw.backend.addResource({ backend });
log(`Training on "${backend}"`);

const result = await trainCircle(gw, {
    resource,
    "onEpoch": (epoch, loss) => {
        if (epoch % 5 === 4) {
            log(`epoch ${epoch + 1}: loss ${loss.toFixed(4)}`);
        }
    }
});

drawMap(document.querySelector("#map"), result.map);
log(`Accuracy ${(result.accuracy * 100).toFixed(1)}%, trained in ${result.seconds.toFixed(2)} s`);

// Frees the device and the memory on it.
await gw.backend.removeResource(resource);
