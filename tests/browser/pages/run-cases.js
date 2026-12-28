// Runs the cases of ../../cases/webgpu/ in this page, then the library's bundles for browsers (the
// browser build, and the full ES module, which keeps running in browsers), and leaves the
// outcome in `window.outcome` (a Promise) for tests/browser/browser-webgpu.test.js:
// { results: [{ name, ok, error, skipped }], f16, adapter }, or { skipped }, or { error }.

import { isSoftware } from "../../../src/backend/webgpu/device/target.js";
import { cases, openDevices } from "../../cases/webgpu/index.js";

const log = (text) => {
    document.getElementById("log").textContent += `${text}\n`;
};

// The built library, from `file`, finds WebGPU in a browser and runs a model on it. "auto" takes it
// on a GPU, and passes over it on an adapter that runs on the CPU (SwiftShader), where the model
// runs on "webgpu" asked for by name.
async function bundleCase(file) {
    if (!(await fetch(file, { "method": "HEAD" })).ok) {
        return { "skipped": "dist/ is not built (npm run build)" };
    }
    const { "default": gw } = await import(file);
    if (!(await gw.backend.isAvailable("webgpu"))) {
        throw new Error("The bundle does not find WebGPU.");
    }
    const software = isSoftware((await navigator.gpu.requestAdapter())?.info);
    const picked = await gw.backend.addResource({ "backend": "auto" });
    const backend = gw.backend.listResources().find((info) => info.id === picked).backend;
    if ((backend === "webgpu") === software) {
        throw new Error(`"auto" picked ${backend} on ${software ? "a software adapter" : "a GPU"}.`);
    }
    let resource = picked;
    if (software) {
        await gw.backend.removeResource(picked);
        resource = await gw.backend.addResource({ "backend": "webgpu" });
    }
    const input = new gw.layers.Input({ "shape": [3] });
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [new gw.layers.Dense({ "units": 2 }).connect(input)],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam(),
        "resources": [resource]
    });
    const probe = new gw.data.Tensor([1, 2, 3, 4, 5, 6], [2, 3]);
    const output = await model.predict(probe);
    const values = await output.data();
    [probe, output].forEach((tensor) => tensor.dispose());
    await model.dispose();
    await gw.backend.removeResource(resource);
    if (values.length !== 4 || !values.every(Number.isFinite)) {
        throw new Error(`Unexpected prediction: ${Array.from(values)}`);
    }
    return null;
}

async function main() {
    const devices = await openDevices();
    if (devices.skipped) {
        return { "skipped": devices.skipped };
    }
    const results = [];
    const bundles = [["browser bundle", "/dist/gradweaver.browser.mjs"], ["full bundle", "/dist/gradweaver.mjs"]]
        .map(([label, file]) => ({ "name": `the ${label} finds WebGPU and runs a model on it`, "run": () => bundleCase(file) }));
    for (const { name, run } of [...cases, ...bundles]) {
        try {
            const outcome = await run(devices);
            results.push({ name, "ok": true, "skipped": outcome?.skipped ?? null });
            log(`ok: ${name}`);
        } catch (error) {
            // WebKit's stack holds no message: both.
            results.push({ name, "ok": false, "error": `${error}\n${error?.stack ?? ""}` });
            log(`FAILED: ${name}: ${error?.message}`);
        }
    }
    const { f16 } = devices.device.target;
    devices.close();
    const info = (await navigator.gpu.requestAdapter())?.info ?? {};
    return { results, f16, "adapter": [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") };
}

// The message and the stack: WebKit's stack does not hold the message.
window.outcome = main().catch((error) => ({ "error": `${error}\n${error?.stack ?? ""}` }));
