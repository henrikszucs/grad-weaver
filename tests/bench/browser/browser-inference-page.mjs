// The page of browser-inference.mjs: times model.predict() of a benchmark of workloads.mjs on a
// backend of this browser, as inference.mjs does in Node: the model untrained, a call being a
// batch from host memory to its scores in host memory; WARMUP calls and passes until two agree
// (`settle`) not timed, then the median of `runs` passes of `calls` calls. It sets
// window.environment and window.predictBenchmark(name, backend, { batches, calls, runs, settle,
// threads }), which resolves to { batch: msPerCall } or { skipped }.

import gw from "../../../dist/gradweaver.mjs";
import { rendererName, samplesOf } from "./browser-samples.mjs";
import { median, modelOf } from "../shared/gradweaver.mjs";
import { BENCHMARKS, WARMUP } from "../shared/workloads.mjs";

async function timed(call, { calls, runs, settle }) {
    for (let index = 0; index < WARMUP; index++) {
        await call();
    }
    const pass = async () => {
        const start = performance.now();
        for (let index = 0; index < calls; index++) {
            await call();
        }
        return (performance.now() - start) / calls;
    };
    for (let count = 0, last = await pass(); count < settle.most; count++) {
        const next = await pass();
        if (Math.abs(next - last) <= settle.tolerance * last) {
            break;
        }
        last = next;
    }
    const times = [];
    for (let run = 0; run < runs; run++) {
        times.push(await pass());
    }
    return median(times);
}

window.predictBenchmark = async (name, backend, settings) => {
    if (!(await gw.backend.isAvailable(backend))) {
        return { "skipped": "not available in this browser" };
    }
    const samples = await samplesOf(name);
    const cpu = backend === "wasm" || backend === "js";
    const resource = await gw.backend.addResource({ backend, ...(cpu ? { "options": { "threads": settings.threads } } : {}) });
    let model = null;
    try {
        model = await modelOf(gw, BENCHMARKS[name], samples, resource);
        const size = samples.shape.reduce((a, b) => a * b, 1);
        const tokens = samples.kind === "tokens";
        const results = {};
        for (const batch of settings.batches ?? [1, BENCHMARKS[name].batch]) {
            const values = new (tokens ? Int32Array : Float32Array)(batch * size);
            for (let index = 0; index < batch; index++) {
                values.set(samples.test[index % samples.test.length].x, index * size);
            }
            results[batch] = await timed(async () => {
                const x = new gw.data.Tensor(values, [batch, ...samples.shape], tokens ? { "dtype": "int32" } : {});
                const scores = await model.predict(x);
                await scores.data();
                x.dispose();
                scores.dispose();
            }, settings);
        }
        return results;
    } catch (error) {
        return { "skipped": `failed: ${error.message}` };
    } finally {
        await model?.dispose();
        await gw.backend.removeResource(resource);
    }
};

window.environment = { "library": gw.version, "browser": navigator.userAgent, "renderer": rendererName(), "cores": navigator.hardwareConcurrency };
