// Runs in the Web Worker that main.mjs starts. A worker has no page, but GradWeaver needs none.
//
// Import maps do not apply inside workers, so this names the library's file: this repository's
// browser build, served by ../serve.mjs. In your own project, give the address you serve
// dist/gradweaver.browser.mjs from.

import gw from "/dist/gradweaver.browser.mjs";
import { trainCircle } from "../shared/demo.mjs";

const report = (text) => postMessage({ "type": "log", text });

try {
    // Workers have WebGPU too. "auto" picks the fastest backend the worker can use: WebGPU if
    // the browser offers it there, the CPU ("wasm", in WebAssembly) otherwise.
    const adapter = await navigator.gpu?.requestAdapter();
    report(`WebGPU in this worker: ${adapter ? "yes" : "no"}`);
    const resource = await gw.backend.addResource({ "backend": "auto" });
    const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
    report(`Training on "${backend}"`);

    const result = await trainCircle(gw, {
        resource,
        "onEpoch": (epoch, loss) => {
            if (epoch % 5 === 4) {
                report(`epoch ${epoch + 1}: loss ${loss.toFixed(4)}`);
            }
        }
    });
    await gw.backend.removeResource(resource);
    postMessage({ "type": "done", ...result });
} catch (error) {
    postMessage({ "type": "error", "message": error instanceof Error ? error.message : String(error) });
}
