// GPU cases: tensors on a resource (data.Tensor's `resource` and to()). Values move to the GPU and
// back in every dtype it holds; predict() on inputs there gives its outputs there, as on the
// host, chained models included; an input that host work reads is read back; what a removed
// resource leaves. Written for any GPU backend (`{ backend, options }`), so that the WebGL cases
// (cases/webgl/tensors.js) run them too; this group runs them on "webgpu". Datasets of such
// tensors are in tensor-datasets.js.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { Random } from "../../../src/core/random.js";
import { caseList, check, newGraph, rejects, same } from "./checks.js";

export const { cases, add } = caseList();

// The cases, as { name, run({ backend, options }) }, for the GPU groups to add (those of
// tensor-datasets.js too).
export const tensorCases = [];

// add(name, run) for a case of any GPU backend: one of `list`, and of `add`'s group on "webgpu".
export function sharedWith(list, addCase) {
    return (name, run) => {
        list.push({ name, run });
        addCase(name, () => run({ "backend": "webgpu", "options": {} }));
    };
}

const shared = sharedWith(tensorCases, add);

// Runs `work(resource)` on a new resource of the backend, removed afterwards.
export async function onResource({ backend, options }, work) {
    const resource = await gw.backend.addResource({ backend, options });
    try {
        return await work(resource);
    } finally {
        await gw.backend.removeResource(resource).catch(() => {});
    }
}

const DTYPES = [
    ["float32", [1.5, -0, Infinity, -(2 ** -126), 3.4e38, NaN]],
    ["int32", [-(2 ** 31), 2 ** 31 - 1, 0, -7, 123456789, 1]],
    ["uint32", [0, 2 ** 32 - 1, 7, 2 ** 31, 65536, 1]],
    ["bool", [1, 0, 1, 1, 0, 0]],
    ["int8", [-128, 127, 0, -1, 5, 64]],
    ["uint8", [0, 255, 128, 1, 7, 200]],
    ["int16", [-32768, 32767, 0, -300, 300, 1]],
    ["uint16", [0, 65535, 300, 1, 2, 40000]],
    ["fp8_e4m3", [0.5, -448, 448, 0, -0.015625, 3]],
    ["fp4_e2m1", [0.5, 1.5, -3, 6, -0, 4]],
    ["int4", [-8, 7, 0, -1, 3, 5]],
    ["bfloat16", [1.5, -2, 3.140625, 0, 1e30, -1e-30]]
];

shared("a tensor moves to the resource and back with its values, in every dtype the resource holds", async (configuration) => {
    await onResource(configuration, async (resource) => {
        const { device } = getResource(resource);
        for (const [dtype, values] of [...DTYPES, ...(typeof Float16Array === "function" ? [["float16", [1.5, -0, 65504, -(2 ** -24), 0.1, NaN]]] : [])]) {
            const host = new gw.data.Tensor(values, [2, 3], { dtype });
            const expected = Array.from(await host.data());
            if (!device.canStore(dtype)) {
                await rejects(host.to(resource), (error) => error instanceof TypeError && error.message.includes(`cannot hold ${dtype}`), `${dtype}: refused`);
                host.dispose();
                continue;
            }
            const moved = await host.to(resource);
            check(moved.resource === resource && moved.dtype === dtype && host.resource === "host", `${dtype}: where the tensors are`);
            same(moved.shape, [2, 3], `${dtype}: shape`);
            same(Array.from(await moved.data()), expected, `${dtype}: values on the resource`);
            same(Array.from(await moved.bytes()), Array.from(await host.bytes()), `${dtype}: stored bytes`);
            const copy = await moved.to(resource);
            moved.dispose();
            const back = await copy.to("host");
            check(back.resource === "host", `${dtype}: back on the host`);
            same(Array.from(await copy.data()), expected, `${dtype}: a copy on the resource outlives the original`);
            same(Array.from(await back.data()), expected, `${dtype}: values back on the host`);
            [host, copy, back].forEach((tensor) => tensor.dispose());
        }
        const float64 = new gw.data.Tensor([1, 2], [2], { "dtype": "float64" });
        await rejects(float64.to(resource), (error) => error instanceof TypeError && error.message.includes("cannot hold float64"), "float64 stays on the host");
        float64.dispose();
        for (const shape of [[], [0, 3]]) {
            const host = new gw.data.Tensor(shape.length === 0 ? [2.5] : [], shape);
            const moved = await host.to(resource);
            same(Array.from(await moved.data()), Array.from(await host.data()), `shape [${shape}]`);
            [host, moved].forEach((tensor) => tensor.dispose());
        }
    });
});

shared("a tensor on the resource counts in gw.memory() until it is freed, and a removed resource's tensors are lost", async (configuration) => {
    const host = new gw.data.Tensor(new Float32Array(1000), [1000]);
    const before = gw.memory();
    let lost;
    await onResource(configuration, async (resource) => {
        const start = gw.memory().bytes[resource] ?? 0;
        const moved = await host.to(resource);
        const during = gw.memory();
        check(during.tensors === before.tensors + 1, "one tensor more");
        check(during.bytes[resource] >= start + 4000, `its bytes under the resource: ${during.bytes[resource]}`);
        moved.dispose();
        moved.dispose();
        check(gw.memory().tensors === before.tensors && (gw.memory().bytes[resource] ?? 0) === start, "freed");
        lost = await host.to(resource);
        await gw.backend.removeResource(resource);
        check(gw.memory().bytes[resource] === undefined, "nothing is counted under a removed resource");
        await rejects(lost.data(), (error) => error instanceof gw.errors.ResourceLostError, "data() of a removed resource's tensor");
        await rejects(lost.to("host"), (error) => error instanceof gw.errors.ResourceLostError, "to() of a removed resource's tensor");
    });
    lost.dispose();
    check(gw.memory().tensors === before.tensors, "disposing a lost tensor is safe");
    host.dispose();
});

// A model of two inputs and two outputs: a dense layer of each, joined, and a second head.
function twoHeads() {
    const a = new gw.layers.Input({ "shape": [3] });
    const b = new gw.layers.Input({ "shape": [2] });
    const joined = new gw.layers.Concatenate({ "axis": 1 }).connect(new gw.layers.Dense({ "units": 4, "activation": "tanh" }).connect(a), b);
    const first = new gw.layers.Dense({ "units": 2 }).connect(joined);
    const second = new gw.layers.Dense({ "units": 1, "activation": "sigmoid" }).connect(joined);
    return { "inputs": [a, b], "outputs": [first, second] };
}

const create = (resource, layers) => gw.model.create({ ...layers, "resources": [resource], "losses": layers.outputs.map(() => new gw.losses.MeanSquaredError()), "optimizer": new gw.optimizers.Adam() });

shared("predict() on inputs on the resource gives its outputs there, as on the host; else on the host", async (configuration) => {
    await onResource(configuration, async (resource) => {
        const model = await create(resource, twoHeads());
        const random = new Random(3, "inputs");
        const a = new gw.data.Tensor(Float32Array.from({ "length": 15 }, () => random.uniform() * 4 - 2), [5, 3]);
        const b = new gw.data.Tensor(Float32Array.from({ "length": 10 }, () => random.uniform()), [5, 2]);
        const fromHost = await model.predict([a, b]);
        const [onA, onB] = [await a.to(resource), await b.to(resource)];
        const fromResource = await model.predict([onA, onB]);
        for (let k = 0; k < 2; k++) {
            check(fromHost[k].resource === "host" && fromResource[k].resource === resource, `output ${k}: where it is`);
            same(fromResource[k].shape, fromHost[k].shape, `output ${k}: shape`);
            same(Array.from(await fromResource[k].data()), Array.from(await fromHost[k].data()), `output ${k}: the same values`);
        }
        const mixed = await model.predict([onA, b]);
        check(mixed.every((tensor) => tensor.resource === "host"), "an input on the host brings the outputs there");
        same(Array.from(await mixed[1].data()), Array.from(await fromHost[1].data()), "mixed: the same values");
        // The second model takes the first's output on the resource, and gives its own there.
        const input = new gw.layers.Input({ "shape": [2] });
        const next = await create(resource, { "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 3 }).connect(input)] });
        const chained = await next.predict(fromResource[0]);
        const reference = await next.predict(fromHost[0]);
        check(chained.resource === resource, "a chained model's output stays on the resource");
        same(Array.from(await chained.data()), Array.from(await reference.data()), "chained: the same values");
        await rejects(model.predict([onA, (() => {
            const gone = new gw.data.Tensor([1, 2], [1, 2]);
            gone.dispose();
            return gone;
        })()]), (error) => /disposed/.test(error.message), "a disposed input");
        [a, b, onA, onB, chained, reference, ...fromHost, ...fromResource, ...mixed].forEach((tensor) => tensor.dispose());
        await next.dispose();
        await model.dispose();
    });
});

shared("predict() reads back an input on another resource, and a CPU model takes one on a GPU", async (configuration) => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    try {
        await onResource(configuration, async (resource) => {
            await onResource(configuration, async (other) => {
                const model = await create(resource, twoHeads());
                const onCpu = await create(cpu, twoHeads());
                const a = new gw.data.Tensor([0.5, -1, 2, 1, 1, 1], [2, 3]);
                const b = new gw.data.Tensor([0.25, 0.75, -1, 0], [2, 2]);
                const [elsewhereA, elsewhereB] = [await a.to(other), await b.to(other)];
                const fromHost = await model.predict([a, b]);
                const fromOther = await model.predict([elsewhereA, elsewhereB]);
                check(fromOther.every((tensor) => tensor.resource === "host"), "inputs on another resource give outputs on the host");
                same(Array.from(await fromOther[0].data()), Array.from(await fromHost[0].data()), "the same values");
                const cpuResults = await onCpu.predict([elsewhereA, elsewhereB]);
                const cpuReference = await onCpu.predict([a, b]);
                check(cpuResults.every((tensor) => tensor.resource === "host"), "a CPU model's outputs are on the host");
                same(Array.from(await cpuResults[1].data()), Array.from(await cpuReference[1].data()), "the CPU's values");
                [a, b, elsewhereA, elsewhereB, ...fromHost, ...fromOther, ...cpuResults, ...cpuReference].forEach((tensor) => tensor.dispose());
                await onCpu.dispose();
                await model.dispose();
            });
        });
    } finally {
        await gw.backend.removeResource(cpu);
    }
});

shared("a step on inputs on the resource reads back those that host work reads, and keeps on the resource what it can hold", async (configuration) => {
    await onResource(configuration, async (resource) => {
        const { device } = getResource(resource);
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3]);
        // float64 is the host's: the cast reads the input on the host.
        const wide = ops.mul(ops.cast(x, "float64"), 2);
        const fetches = [ops.mul(x, 3), wide, ops.cast(wide, "float32"), x];
        const executable = new Executable(graph, { fetches }, { "backend": getResource(resource).backend, device, resource });
        const variables = new DeviceVariableStore(graph, device);
        const host = new gw.data.Tensor([1, -2, 0.5, 4, 8, -0.25], [2, 3]);
        const fed = await host.to(resource);
        for (const keep of [false, true, true]) {
            const results = await executable.run({ "feeds": { "x": fed }, variables, keep });
            same(results.map((tensor) => tensor.resource), keep ? [resource, "host", resource, resource] : ["host", "host", "host", "host"], `keep ${keep}: where the results are`);
            same(Array.from(await results[0].data()), [3, -6, 1.5, 12, 24, -0.75], `keep ${keep}: on the device`);
            same(Array.from(await results[1].data()), [2, -4, 1, 8, 16, -0.5], `keep ${keep}: on the host`);
            same(Array.from(await results[2].data()), [2, -4, 1, 8, 16, -0.5], `keep ${keep}: uploaded`);
            same(Array.from(await results[3].data()), [1, -2, 0.5, 4, 8, -0.25], `keep ${keep}: the input itself`);
            results.forEach((tensor) => tensor.dispose());
        }
        [host, fed].forEach((tensor) => tensor.dispose());
        variables.dispose();
        executable.dispose();
    });
});
