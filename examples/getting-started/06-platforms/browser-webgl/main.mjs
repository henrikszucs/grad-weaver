// The browser, with WebGL only: the GPU path for browsers and devices without WebGPU.
//
// Run it:  node examples/getting-started/06-platforms/serve.mjs
//          then open http://localhost:8080/examples/getting-started/06-platforms/browser-webgl/
//
// GradWeaver's WebGL backends are "webgl2" on WebGL 2 and "webgl" on WebGL 1. This page names
// them, WebGL 2 first, so that it uses WebGL even where the browser also has WebGPU (which "auto"
// would take), and trains on the CPU ("js") where neither is available.

import gw from "gradweaver";
import { trainCircle } from "../shared/demo.mjs";
import { drawMap, log, showErrors } from "../shared/page.mjs";

showErrors();

// "webgl2" needs WebGL 2, which nearly every browser has; "webgl" needs WebGL 1, which older
// devices have, and is faster where it can render to float textures (OES_texture_float,
// WEBGL_color_buffer_float): elsewhere it packs each value into four bytes. This asks the
// browser directly, to show what it offers.
const gl2 = document.createElement("canvas").getContext("webgl2");
const gl1 = document.createElement("canvas").getContext("webgl");
const floats1 = Boolean(gl1?.getExtension("OES_texture_float") && gl1?.getExtension("WEBGL_color_buffer_float"));
log(`WebGL 2 in this browser: ${gl2 ? "yes" : "no"}`);
log(`WebGL 1 in this browser: ${gl1 ? "yes" : "no"}, rendering to float textures: ${floats1 ? "yes" : "no"}`);
// A browser has only a few WebGL contexts; give these back.
for (const gl of [gl2, gl1]) {
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
}

// isAvailable() checks the same, and that GradWeaver has the backend: WebGL 2 first.
let backend = "js";
for (const candidate of ["webgl2", "webgl"]) {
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

await gw.backend.removeResource(resource);
