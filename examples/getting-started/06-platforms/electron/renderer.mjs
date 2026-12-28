// Runs in the Electron window: Chromium, without Node.js. Started by index.html.
//
// The library is imported by the path of its file. The page's content security policy rules
// out an inline import map (which the browser examples use to write "gradweaver"), and a
// bundler is not needed for this. The window has no Node.js, so it takes the browser build,
// without "vulkan" and "cuda". In your own app the path is
// ../node_modules/gradweaver/dist/gradweaver.browser.mjs, or whatever your bundler makes of
// "gradweaver" (one that builds for browsers takes the browser build by itself).

import gw from "../../../../dist/gradweaver.browser.mjs";
import { trainCircle } from "../shared/demo.mjs";
import { drawMap, log, showErrors } from "../shared/page.mjs";

showErrors();

const adapter = await navigator.gpu?.requestAdapter();
log(`WebGPU in this window: ${adapter ? "yes" : "no"}`);

// "auto" picks the fastest backend the window can use: WebGPU, then WebGL 2 or WebGL 1 (not
// implemented yet), then the CPU: "wasm" (WebAssembly), or "js" where the page's content
// security policy does not allow WebAssembly.
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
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
