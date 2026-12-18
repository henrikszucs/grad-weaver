// GPU cases: compile.fallback, on a device with memory of its own. An op the device's backend has
// no kernel for runs on the fallback resource: on the host with the "js" kernels, or as a step of
// its own on a resource of another backend ("wasm", another GPU), values moving through the host
// (src/core/runtime/executable/fallback.js). They run on the backend of the devices they are given
// (`devices.backend`, default gpuBackend's: "webgpu", or "vulkan" and "cuda", which run them too), so that
// the WebGL cases run them too.

import gw from "../../../src/index.js";
import { listKernels, registerKernel } from "../../../src/backend/kernels.js";
import { getResource } from "../../../src/backend/registry.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { defineReferenceKernel, getReferenceKernel } from "../../../src/ops/reference/index.js";
import { defineOp } from "../../../src/ops/registry.js";
import { agree, caseList, check, compare, gpuBackend, newGraph, same, throws } from "./checks.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

export const { cases, add } = caseList();

const backendOf = (devices) => devices.backend ?? gpuBackend.name;

// An op that only the CPU backends have a kernel for ("wasm" runs the "js" kernels): a quarter
// of x, exact in every float dtype.
defineOp({ "name": "testQuarter", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "grad": (ops, inputs, outputs, [g]) => [ops.mul(g, 0.25)] });
defineReferenceKernel("testQuarter", ([x], attrs, output) => {
    const result = output.data ?? new (getDType(output.dtype).array)(x.data.length);
    for (let i = 0; i < x.data.length; i++) {
        result[i] = x.data[i] / 4;
    }
    return result;
});
registerKernel({ "op": "testQuarter", "backend": "js", "name": "js.testQuarter.test", "create": (node) => ({ "run": (inputs, output) => getReferenceKernel("testQuarter")(inputs, node.attrs, output) }) });

// An op that only WebGL 1 has a kernel for, its "neg" kernel: for a fallback from another GPU.
defineOp({ "name": "testNegated", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x });
defineReferenceKernel("testNegated", ([x], attrs, output) => {
    const result = output.data ?? new (getDType(output.dtype).array)(x.data.length);
    for (let i = 0; i < x.data.length; i++) {
        result[i] = -x.data[i];
    }
    return result;
});
registerKernel({ "op": "testNegated", "backend": "webgl", "name": "webgl.testNegated.test", "dtypes": ["float32"], "create": (node, device) => listKernels("webgl", "neg").find((kernel) => kernel.name === "webgl.neg.generated").create(node, device) });

// The fallback option of an Executable for the resource `id`.
const fallbackOf = (id) => ({ "resource": id, "backend": getResource(id).backend, "device": getResource(id).device });

// x times 3, its quarter (on the fallback), times 2.
function quartered() {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    return { graph, "fetches": [ops.mul(ops.testQuarter(ops.mul(x, 3)), 2)] };
}
const FEEDS = { "x": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]] };
const QUARTERED = [1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12];

add("an op the GPU has no kernel for runs on a fallback resource of another backend, its values through the host", async (devices) => {
    const backend = backendOf(devices);
    const { device } = devices;
    const wasm = await gw.backend.addResource({ "backend": "wasm" });
    try {
        const { graph, fetches } = quartered();
        const results = await compare(device, graph, { fetches }, FEEDS, { backend, "fallback": fallbackOf(wasm), "exact": true });
        same(results[0], QUARTERED, "the quarter on \"wasm\" between work on the GPU");
        const executable = new Executable(graph, { fetches }, { backend, device, "fallback": fallbackOf(wasm) });
        try {
            check(executable.plan(2).nodes.some((node) => node.op === "testQuarter" && node.kernel === `${wasm}: js.testQuarter.test`), "plan() names the resource and its kernel");
            check(executable.notes.some((note) => note.code === "op-on-fallback" && note.op === "testQuarter" && note.fallback === wasm), "diagnostics tell");
        } finally {
            executable.dispose();
        }
        // A fallback of "js" runs it on the host with the rest of the host work, as before.
        const cpu = await gw.backend.addResource({ "backend": "js" });
        try {
            same((await compare(device, graph, { fetches }, FEEDS, { backend, "fallback": fallbackOf(cpu), "exact": true }))[0], QUARTERED, "the quarter on the host");
        } finally {
            await gw.backend.removeResource(cpu);
        }
    } finally {
        await gw.backend.removeResource(wasm);
    }
});

add("a fallback that has no kernel for the op either is a compile error that says so", async (devices) => {
    const backend = backendOf(devices);
    const { graph, fetches } = quartered();
    // Another resource of the same backend, which lacks the op as well.
    const fallback = { "resource": "test-fallback", backend, "device": devices.device };
    throws(
        () => new Executable(graph, { fetches }, { backend, "device": devices.device, fallback }),
        (error) => error instanceof gw.errors.CompileError && error.diagnostics.some((diagnostic) => diagnostic.resource === "test-fallback" && diagnostic.ops?.includes("testQuarter")),
        "a fallback of the same backend"
    );
});

add("a model trains with an op on its fallback resource as on the CPU", async (devices) => {
    const backend = backendOf(devices);
    class Quarter extends gw.layers.Layer {
        call([x], ops) {
            return ops.testQuarter(x);
        }
    }
    const trainOn = async (resource, compile) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const hidden = new Quarter().connect(new gw.layers.Dense({ "units": 6, "activation": "tanh", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 3 }) }).connect(input));
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 4 }) }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "resources": [resource], compile, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
        try {
            const history = await model.fit(arrayDataset(waveSamples(32), { "batch": 8 }), { "epochs": 2 });
            return { "losses": history.map((epoch) => epoch.losses.train[0]), "diagnostics": model.diagnostics(), "plan": model.plan() };
        } finally {
            await model.dispose();
        }
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const wasm = await gw.backend.addResource({ "backend": "wasm" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        const reference = await trainOn(cpu, {});
        const trained = await trainOn(gpu, { "fallback": `resource:${wasm}` });
        agree(trained.losses, reference.losses, "float64", 1e-4, "losses");
        check(trained.diagnostics.some((diagnostic) => diagnostic.code === "op-on-fallback" && diagnostic.fallback === wasm && diagnostic.ops.includes("testQuarter")), "diagnostics() names the fallback");
        check(trained.plan.nodes.some((node) => node.kernel === `${wasm}: js.testQuarter.test`), "plan() shows the op on the fallback");
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(wasm);
        await gw.backend.removeResource(cpu);
    }
});

add("an op runs on a fallback GPU of another backend that has a kernel for it", async (devices) => {
    const backend = backendOf(devices);
    // Only WebGL 1 has a kernel for the op; there is no WebGL in Node, and WebKit's WebGL 1 is refused.
    if (backend === "webgl" || !(await gw.backend.isAvailable("webgl"))) {
        return;
    }
    const other = await gw.backend.addResource({ "backend": "webgl" }).catch((error) => {
        if (error instanceof gw.errors.DeviceRefusedError) {
            return null;
        }
        throw error;
    });
    if (other === null) {
        return;
    }
    try {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 4]);
        const fetches = [ops.add(ops.testNegated(ops.mul(x, 3)), 1)];
        const results = await compare(devices.device, graph, { fetches }, FEEDS, { backend, "fallback": fallbackOf(other), "exact": true });
        same(results[0], [-2, -5, -8, -11, -14, -17, -20, -23], "negated on WebGL 1 between work on this GPU");
        const executable = new Executable(graph, { fetches }, { backend, "device": devices.device, "fallback": fallbackOf(other) });
        try {
            check(executable.plan(2).nodes.some((node) => node.kernel === `${other}: webgl.testNegated.test`), "plan() names the other GPU's kernel");
        } finally {
            executable.dispose();
        }
    } finally {
        await gw.backend.removeResource(other);
    }
});
