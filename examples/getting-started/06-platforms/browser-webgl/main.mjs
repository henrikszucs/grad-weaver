// The browser, with WebGL only: the GPU path for browsers and devices without WebGPU.
//
// Run it:  npm run build && node examples/getting-started/06-platforms/serve.mjs
//          then open http://localhost:8080/examples/getting-started/06-platforms/browser-webgl/
//
// GradWeaver's WebGL backend is not implemented yet, so for now this page trains on the CPU
// ("js"). It will use WebGL without any change once the backend exists.

import gw from "gradweaver";
import { trainCircle } from "../shared/demo.mjs";
import { drawMap, log, showErrors } from "../shared/page.mjs";

showErrors();

// GradWeaver's WebGL backend needs WebGL 2 and float textures (EXT_color_buffer_float), which
// nearly every browser has. This asks the browser directly, to show what it offers.
const gl = document.createElement("canvas").getContext("webgl2");
const floatTextures = Boolean(gl?.getExtension("EXT_color_buffer_float"));
log(`WebGL 2 in this browser: ${gl ? "yes" : "no"}, with float textures: ${floatTextures ? "yes" : "no"}`);
// A browser has only a few WebGL contexts; give this one back.
gl?.getExtension("WEBGL_lose_context")?.loseContext();

// isAvailable("webgl") checks the same, and that GradWeaver has the backend.
const backend = await gw.backend.isAvailable("webgl") ? "webgl" : "js";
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
