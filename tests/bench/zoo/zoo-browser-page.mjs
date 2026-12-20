// The page of zoo-browser.mjs: a network of networks.mjs on a backend of this browser, from the
// sources (src/), timed as zoo.mjs times it in Node (timing.mjs). It sets window.environment and
// window.measureZoo(name, backend, { batches, runs, warmUp, threads }), which gives { batch, step,
// prediction } (ms), { skipped } where the backend is not here, or { failed: { stage, name,
// message } }, since finding those is part of what this is for.

import gw from "../../../src/index.js";
import { rendererName } from "../browser/browser-samples.mjs";
import { NETWORKS } from "./networks.mjs";
import { predictionTime, stepTime } from "./timing.mjs";

const CPUS = new Set(["js", "wasm"]);

window.measureZoo = async (name, backend, { batches, runs, warmUp, threads }) => {
    if (!(await gw.backend.isAvailable(backend))) {
        return { "skipped": "not available in this browser" };
    }
    const network = NETWORKS[name];
    const cpu = CPUS.has(backend);
    const result = { "batch": cpu ? network.cpuBatch : network.batch, "stage": "adding the resource" };
    let resource = null;
    let model = null;
    try {
        resource = await gw.backend.addResource({ backend, ...(cpu ? { "options": { threads } } : {}) });
        result.stage = "build";
        model = await network.create(gw, { "resources": [resource] });
        result.stage = "training steps";
        result.step = await stepTime(model, network, result.batch, { batches, runs, warmUp });
        result.stage = "predictions";
        result.prediction = await predictionTime(model, network, result.batch, resource, backend);
        result.stage = null;
    } catch (error) {
        result.failed = { "stage": result.stage, "name": error.name, "message": String(error.message).slice(0, 1200) };
    } finally {
        await model?.dispose().catch(() => {});
        if (resource !== null) {
            await gw.backend.removeResource(resource).catch(() => {});
        }
    }
    return result;
};

window.environment = { "library": gw.version, "browser": navigator.userAgent, "renderer": rendererName(), "cores": navigator.hardwareConcurrency };
