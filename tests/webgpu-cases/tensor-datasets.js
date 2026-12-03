// GPU cases: datasets of tensors on a resource. A copy on the device takes a range of one buffer
// into a range of another; a batch of samples on the resource is stacked there and trains as one
// of host samples, without uploading it; a batch of samples on different resources is stacked on
// the host; a model on two resources takes such a dataset too; the cache keeps samples there.
// Written for any GPU backend, as tensors.js, whose helpers it shares; webgl-cases/tensors.js
// runs them too.

import gw from "../../src/index.js";
import { getResource } from "../../src/backend/resources.js";
import { Random } from "../../src/core/random.js";
import { stackAll } from "../../src/data/stack.js";
import { caseList, check, rejects, same } from "./checks.js";
import { onResource, sharedWith } from "./tensors.js";

export const { cases, add } = caseList();

// The cases, as { name, run({ backend, options }) }, for the GPU groups to add.
export const datasetCases = [];

const shared = sharedWith(datasetCases, add);

const random = new Random(5, "samples");
const SAMPLES = Array.from({ "length": 21 }, () => ({
    "x": Array.from({ "length": 5 }, () => random.uniform() * 2 - 1),
    "y": Array.from({ "length": 2 }, () => random.uniform())
}));

// A tensor of `values` on `resource` ("host" or a resource id).
async function tensorOn(values, shape, resource) {
    const host = new gw.data.Tensor(values, shape);
    if (resource === "host") {
        return host;
    }
    const moved = await host.to(resource);
    host.dispose();
    return moved;
}

// A loader whose samples are on `resource`, which counts its calls in `calls.count`.
const loaderOn = (resource, calls = { "count": 0 }) => async ({ x, y }) => {
    calls.count++;
    return { "x": await tensorOn(x, [5], resource), "y": await tensorOn(y, [2], resource) };
};

// Trains a model whose weights follow from seeds, so that every one starts alike, on the samples
// as `loader` gives them; its losses and an evaluation.
async function train(resources, loader, { epochs = 2, cacheMemory = 0 } = {}) {
    const input = new gw.layers.Input({ "shape": [5] });
    const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], resources,
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const dataset = new gw.data.Dataset(loader, { "batch": 4, cacheMemory });
    dataset.add(...SAMPLES);
    const history = await model.fit(dataset, { epochs });
    const evaluation = await model.evaluate(dataset);
    await model.dispose();
    dataset.dispose();
    return { "losses": history.map((epoch) => epoch.losses.train[0]), "evaluation": evaluation.losses[0] };
}

shared("a copy on the device takes a range of one buffer into a range of another, and leaves the rest", async (configuration) => {
    await onResource(configuration, async (resource) => {
        const { device } = getResource(resource);
        const count = 1000;
        // The bytes of `values` values: an offset.
        const at = (values) => device.byteLength("float32", values);
        const [source, target, whole] = [0, 1, 2].map(() => device.allocate(at(count)));
        device.write(source, Float32Array.from({ "length": count }, (_, index) => index), "float32");
        device.write(target, new Float32Array(count).fill(-1), "float32");
        device.copy(source, target, at(50), at(7), at(300));
        device.copy(source, target, at(1), at(999), 0);
        device.copy(source, target, at(64), at(100), at(936));
        device.copy(source, whole, at(count));
        const reads = [device.read(target, "float32", count), device.read(whole, "float32", count)];
        await device.submit();
        const [ranges, copied] = await Promise.all(reads);
        const expected = new Array(count).fill(-1);
        for (let k = 0; k < 50; k++) {
            expected[300 + k] = 7 + k;
        }
        expected[0] = 999;
        for (let k = 0; k < 64; k++) {
            expected[936 + k] = 100 + k;
        }
        same(Array.from(ranges), expected, "ranges, across rows and up to the end");
        same(Array.from(copied), Array.from({ "length": count }, (_, index) => index), "a whole buffer");
        [source, target, whole].forEach((buffer) => device.free(buffer));
    });
});

shared("samples on the resource are stacked there and train as host samples do, without being uploaded", async (configuration) => {
    await onResource(configuration, async (resource) => {
        const { device } = getResource(resource);
        // Counts the writes of a batch's inputs: 4 samples of 5 values.
        let writes = 0;
        device.write = function (buffer, values, dtype) {
            writes += values.length === 20 ? 1 : 0;
            return Object.getPrototypeOf(this).write.call(this, buffer, values, dtype);
        };
        try {
            const fromHost = await train([resource], loaderOn("host"));
            const uploaded = writes;
            writes = 0;
            const fromResource = await train([resource], loaderOn(resource));
            check(uploaded >= 10 && writes === 0, `the host's batches are uploaded (${uploaded}), the resource's are not (${writes})`);
            same(fromResource, fromHost, "the same losses and evaluation");
        } finally {
            delete device.write;
        }
    });
});

shared("a batch is stacked on the host where its samples are not all on one resource", async (configuration) => {
    await onResource(configuration, async (resource) => {
        await onResource(configuration, async (other) => {
            const values = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
            const stackOn = async (places) => {
                const samples = await Promise.all(places.map(async (place, k) => ({ "x": [await tensorOn(values[k], [3], place)], "y": [await tensorOn([k], [1], "host")] })));
                const { x, y } = await stackAll(samples);
                const result = { "where": x[0].resource, "values": Array.from(await x[0].data()), "shape": x[0].shape, "y": Array.from(await y[0].data()) };
                [...x, ...y, ...samples.flatMap((sample) => [...sample.x, ...sample.y])].forEach((tensor) => tensor.dispose());
                return result;
            };
            const expected = { "values": values.flat(), "shape": [3, 3], "y": [0, 1, 2] };
            same(await stackOn([resource, resource, resource]), { "where": resource, ...expected }, "all on the resource");
            same(await stackOn([resource, "host", resource]), { "where": "host", ...expected }, "one on the host");
            same(await stackOn([resource, other, resource]), { "where": "host", ...expected }, "on two resources");
            const lost = { "x": [await tensorOn([1, 2, 3], [3], other)], "y": [await tensorOn([0], [1], "host")] };
            await gw.backend.removeResource(other);
            await rejects(stackAll([lost, lost]), (error) => error instanceof gw.errors.ResourceLostError, "samples of a removed resource");
            [...lost.x, ...lost.y].forEach((tensor) => tensor.dispose());
        });
    });
});

shared("a model on two resources trains on samples on one of them as on host samples", async (configuration) => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    try {
        await onResource(configuration, async (resource) => {
            const fromHost = await train([resource, cpu], loaderOn("host"));
            const fromResource = await train([resource, cpu], loaderOn(resource));
            same(fromResource, fromHost, "the same losses and evaluation");
        });
    } finally {
        await gw.backend.removeResource(cpu);
    }
});

shared("the cache keeps samples on the resource between epochs, and gives their memory back", async (configuration) => {
    await onResource(configuration, async (resource) => {
        const before = gw.memory();
        const calls = { "count": 0 };
        const cached = await train([resource], loaderOn(resource, calls), { "epochs": 3, "cacheMemory": 1e6 });
        check(calls.count === SAMPLES.length, `each sample is loaded once: ${calls.count}`);
        const reference = await train([resource], loaderOn(resource));
        same(cached.losses.slice(0, 2), reference.losses, "the cache changes nothing");
        const after = gw.memory();
        check(after.tensors === before.tensors && (after.bytes[resource] ?? 0) === (before.bytes[resource] ?? 0), `the memory is given back: ${JSON.stringify(after)}`);
    });
});
