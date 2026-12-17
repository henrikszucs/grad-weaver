// The page of browser-profile.mjs: trains a benchmark of workloads.mjs on "webgl2" or "webgl", from
// the sources (src/), and times every draw of the timed steps (browser-timing.mjs). It sets
// window.environment and window.profileBenchmark(name, backend, { steps, kernels, serial })
// (kernels forced by op, the compile option; serial: each draw waited for), which resolves to
// { msPerStep, gpuPerStep, cpuPerStep, drawsPerStep, disjoint, programs, kernels, sequence } or
// { skipped }: programs [{ label, draws, gpu, cpu }] per step, kernels { name: count } of the
// plan, and sequence [{ label, gpu }] the draws of the last step, in order.

import gw from "../../../src/index.js";
import { rendererName, samplesOf } from "./browser-samples.mjs";
import { perProgram, startTiming, stopTiming } from "./browser-timing.mjs";
import { modelOf, trainingSets } from "../shared/gradweaver.mjs";
import { BENCHMARKS, WARMUP } from "../shared/workloads.mjs";

window.profileBenchmark = async (name, which, { steps, kernels: forced = {}, serial = false }) => {
    const [backend, texels] = which.split(":");
    if (!(await gw.backend.isAvailable(backend))) {
        return { "skipped": `"${backend}" is not available in this browser` };
    }
    const benchmark = BENCHMARKS[name];
    const samples = await samplesOf(name);
    const resource = await gw.backend.addResource({ backend, ...(texels ? { "options": { texels } } : {}) });
    const model = await modelOf(gw, benchmark, samples, resource, Object.keys(forced).length > 0 ? { "kernels": forced } : undefined);
    try {
        const [warmup, timed] = trainingSets(gw, benchmark, samples, steps);
        await model.fit(warmup, { "epochs": 1 });
        startTiming({ serial });
        const start = performance.now();
        await model.fit(timed, { "epochs": 1 });
        const elapsed = performance.now() - start;
        const { draws, disjoint, "timed": any } = await stopTiming();
        if (!any) {
            return { "skipped": `"${backend}" has no timer queries in this browser` };
        }
        const count = steps - WARMUP;
        const programs = perProgram(draws, count);
        const kernels = {};
        for (const node of model.plan().nodes) {
            kernels[node.kernel] = (kernels[node.kernel] ?? 0) + 1;
        }
        const total = (key) => programs.reduce((sum, row) => sum + row[key], 0);
        return {
            "msPerStep": elapsed / count, "gpuPerStep": total("gpu"), "cpuPerStep": total("cpu"), "drawsPerStep": total("draws"),
            disjoint, programs, kernels, "sequence": draws.slice(-Math.round(draws.length / count)).map(({ label, gpu }) => ({ label, gpu }))
        };
    } catch (error) {
        return { "skipped": `failed: ${error.message}` };
    } finally {
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
};

window.environment = { "library": gw.version, "browser": navigator.userAgent, "renderer": rendererName() };
