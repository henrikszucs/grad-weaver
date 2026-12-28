// GPU cases: steps fed and read on a device (src/core/runtime/executable/, the executable's
// `fedOnDevice` and `handOver`, which eager ops and Computations set). Inputs fed on the device
// are read where they are, and count as there for placement; results are handed to their tensors,
// so the step holds none of either between runs; a run that reads nothing back sends its work
// without waiting for the device's check of it; a number fed again unchanged is not written again.
// They run on the backend of the devices they are given (`devices.backend`, default gpuBackend's:
// "webgpu", or "vulkan" and "cuda", which run them too), so that the WebGL cases run them too.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { caseList, check, gpuBackend, newGraph, rejects, same } from "./checks.js";

export const { cases, add } = caseList();

const backendOf = (devices) => devices.backend ?? gpuBackend.name;

// Runs `work(resource, device)` on a new resource of the cases' backend, removed afterwards.
async function onNewResource(devices, work) {
    const resource = await gw.backend.addResource({ "backend": backendOf(devices), "options": devices.options ?? {} });
    try {
        return await work(resource, getResource(resource).device);
    } finally {
        await gw.backend.removeResource(resource).catch(() => {});
    }
}

// A step on the resource: one that reads `x` and `y` where they are fed and hands its results over
// (`handed`), or one that copies both.
function stepOn(graph, fetches, resource, handed) {
    const { backend, device } = getResource(resource);
    return new Executable(graph, { fetches }, { backend, device, resource, ...(handed ? { "fedOnDevice": ["x", "y"], "handOver": true } : {}) });
}

// Calls `work()` with `name` of the device replaced by `replacement(original)`, and puts it back.
async function replacing(device, name, replacement, work) {
    const original = device[name];
    device[name] = replacement((...args) => original.apply(device, args));
    try {
        return await work();
    } finally {
        delete device[name];
    }
}

add("a step that reads its inputs where they are and hands its results over gives a copying step's results", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [64]);
        const y = ops.input("y", [64]);
        const sum = ops.add(x, ops.mul(y, 2));
        // Computed, a view of it, the same value again, an input, a view of an input, a scalar.
        const fetches = [sum, ops.reshape(sum, [8, 8]), sum, x, ops.reshape(y, [8, 8]), ops.reduceSum(x)];
        const feeds = {
            "x": await new Tensor(Float32Array.from({ "length": 64 }, (_, k) => k - 20), [64]).to(resource),
            "y": await new Tensor(Float32Array.from({ "length": 64 }, (_, k) => 3 * k), [64]).to(resource)
        };
        const copying = stepOn(graph, fetches, resource, false);
        const handing = stepOn(graph, fetches, resource, true);
        let before = null;
        try {
            for (let round = 0; round < 3; round++) {
                const expected = await Promise.all((await copying.run({ feeds, "keep": true })).map(async (tensor) => {
                    const values = Array.from(await tensor.data());
                    tensor.dispose();
                    return values;
                }));
                const actual = await handing.run({ feeds, "keep": true });
                actual.forEach((tensor, k) => check(tensor.resource === resource, `fetch ${k} is on the resource, round ${round}`));
                // Each result is a tensor of its own: disposing one leaves the others.
                actual[0].dispose();
                for (let k = 1; k < fetches.length; k++) {
                    same(Array.from(await actual[k].data()), expected[k], `fetch ${k}, round ${round}`);
                }
                // The results of the run before are untouched by this one.
                if (before !== null) {
                    for (let k = 1; k < fetches.length; k++) {
                        same(Array.from(await before[k].data()), expected[k], `fetch ${k} of the round before, after round ${round}`);
                    }
                    before.slice(1).forEach((tensor) => tensor.dispose());
                }
                before = actual;
            }
        } finally {
            before?.slice(1).forEach((tensor) => tensor.dispose());
            copying.dispose();
            handing.dispose();
            Object.values(feeds).forEach((tensor) => tensor.dispose());
        }
    });
});

// Placement counted every fed input as on the host, so the sum of 10^6 values of a GPU tensor ran
// on the host, after a read of 4 MB (the eager ops plan, step 1).
add("a reduction to a scalar of a tensor fed on the device runs on the device", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const { graph, ops } = newGraph();
        const fetches = [ops.reduceSum(ops.input("x", [4096]))];
        const kernelOf = (handed) => {
            const step = stepOn(graph, fetches, resource, handed);
            try {
                return step.plan(1).nodes.find((node) => node.op.includes("reduceSum")).kernel;
            } finally {
                step.dispose();
            }
        };
        check(kernelOf(false).startsWith("js."), `fed as from the host, on the host: ${kernelOf(false)}`);
        check(!kernelOf(true).startsWith("js."), `fed on the device, on the device: ${kernelOf(true)}`);
        const x = await new Tensor(Float32Array.from({ "length": 4096 }, (_, k) => k % 7), [4096]).to(resource);
        const step = stepOn(graph, fetches, resource, true);
        try {
            const [sum] = await step.run({ "feeds": { x }, "keep": true });
            same(Array.from(await sum.data()), [12285], "the sum");
            sum.dispose();
        } finally {
            step.dispose();
            x.dispose();
        }
    });
});

add("a step that hands its results over holds none of its inputs and results between runs", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const size = 1 << 16;
        const { graph, ops } = newGraph();
        const fetches = [ops.exp(ops.input("x", [size]))];
        const x = await new Tensor(new Float32Array(size).fill(0.5), [size]).to(resource);
        const held = async (handed) => {
            const before = gw.memory().bytes[resource] ?? 0;
            const step = stepOn(graph, fetches, resource, handed);
            try {
                for (let round = 0; round < 3; round++) {
                    const [result] = await step.run({ "feeds": { x }, "keep": true });
                    result.dispose();
                }
                return (gw.memory().bytes[resource] ?? 0) - before;
            } finally {
                step.dispose();
            }
        };
        try {
            // A result takes 4 bytes a value, 262,144 bytes.
            const copied = await held(false);
            check(copied >= 2 * 4 * size, `a copying step holds a buffer of its input and one of its result: ${copied} bytes`);
            const handed = await held(true);
            check(handed < 4096, `a step that hands its results over holds neither: ${handed} bytes`);
        } finally {
            x.dispose();
        }
    });
});

add("a step that reads an input on the device refuses that input on the host", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const { graph, ops } = newGraph();
        const step = stepOn(graph, [ops.neg(ops.input("x", [4]))], resource, true);
        const x = new Tensor([1, 2, 3, 4], [4]);
        try {
            await rejects(step.run({ "feeds": { x }, "keep": true }), (error) => error instanceof TypeError && error.message.includes("Input \"x\" is a tensor on the host"), "a tensor on the host");
        } finally {
            step.dispose();
            x.dispose();
        }
    });
});

add("a run that hands its results over and reads nothing back does not wait for the device's check; one that reads waits", async (devices) => {
    await onNewResource(devices, async (resource, device) => {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [16]);
        const step = stepOn(graph, [ops.exp(x), ops.reduceSum(x)], resource, true);
        const fed = await new Tensor(Float32Array.from({ "length": 16 }, (_, k) => k), [16]).to(resource);
        const waits = [];
        try {
            await replacing(device, "submit", (submit) => (wait = true) => {
                waits.push(wait);
                return submit(wait);
            }, async () => {
                const kept = await step.run({ "feeds": { "x": fed }, "keep": true });
                same(waits, [false], "the submit of a run whose results stay on the device");
                same(Array.from(await kept[1].data()), [120], "the sum kept");
                kept.forEach((tensor) => tensor.dispose());
                waits.length = 0;
                // Results read back to the host.
                const read = await step.run({ "feeds": { "x": fed } });
                check(waits.length > 0 && waits.every((wait) => wait), `the submits of a run that reads its results back wait: ${waits}`);
                same(Array.from(await read[1].data()), [120], "the sum read back");
                read.forEach((tensor) => tensor.dispose());
            });
        } finally {
            step.dispose();
            fed.dispose();
        }
    });
});

add("a number fed again with the value it had at the step's last run is not written again", async (devices) => {
    await onNewResource(devices, async (resource, device) => {
        const { graph, ops } = newGraph();
        const step = stepOn(graph, [ops.mul(ops.input("x", [4]), ops.input("s", [], "float32"))], resource, true);
        const x = await new Tensor([1, 2, 3, 4], [4]).to(resource);
        const once = async (number) => {
            const s = new Tensor([number], []);
            try {
                const [result] = await step.run({ "feeds": { x, s }, "keep": true });
                const values = Array.from(await result.data());
                result.dispose();
                return values;
            } finally {
                s.dispose();
            }
        };
        try {
            same(await once(2), [2, 4, 6, 8], "the first run");
            let writes = 0;
            await replacing(device, "write", (write) => (...args) => {
                writes += 1;
                return write(...args);
            }, async () => {
                same(await once(2), [2, 4, 6, 8], "the same number");
                same(writes, 0, "writes for the same number");
                same(await once(-0.5), [-0.5, -1, -1.5, -2], "another number");
                same(writes, 1, "writes for another number");
            });
        } finally {
            step.dispose();
            x.dispose();
        }
    });
});
