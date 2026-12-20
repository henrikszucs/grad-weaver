// How the zoo's benchmark times a network on a resource, in Node (zoo.mjs) and in a page
// (zoo-browser-page.mjs) alike, as large-clock.mjs times the large networks: a training step as one
// fit() of many batches, the next loaded while one runs (as a training run's steps overlap), the
// least of `runs`, after a warm-up (8 s by default: past NVIDIA's Vulkan driver's stall a few
// seconds into a process); a prediction of a batch, on a GPU its input on the device and its
// outputs left there, waited for each time (a read of 4 bytes after it), the least of three runs
// of 20, after a warm-up of 3 s. Free of Node.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";

// The backends whose devices are waited for through a buffer of their own (WebGL's buffers are
// typed: a prediction there is waited for by reading its outputs, as on a CPU).
const PROBED = new Set(["webgpu", "vulkan", "cuda"]);

// A dataset of `count` batches of `batch` made-up samples of `network`.
function datasetOf(network, batch, count) {
    const sample = network.sample(gw);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { batch });
    dataset.add(...Array.from({ "length": count * batch }, (_, index) => index));
    return dataset;
}

/** The ms of one training step: { batches, runs, warmUp } (ms of warm-up). */
export async function stepTime(model, network, batch, { batches, runs, warmUp = 8000 }) {
    const warm = datasetOf(network, batch, 4);
    for (const start = performance.now(); performance.now() - start < warmUp;) {
        await model.fit(warm, { "epochs": 1 });
    }
    const dataset = datasetOf(network, batch, batches);
    const times = [];
    for (let run = 0; run < runs; run++) {
        const start = performance.now();
        await model.fit(dataset, { "epochs": 1 });
        times.push((performance.now() - start) / batches);
    }
    return Math.min(...times);
}

/** The ms of a prediction of a batch on `resource` of `backend`. */
export async function predictionTime(model, network, batch, resource, backend) {
    // The batch: the made-up samples' inputs one after another.
    const samples = Array.from({ "length": batch }, (_, index) => network.sample(gw)(index));
    const values = await Promise.all(samples.map(({ x }) => x.data()));
    const shape = [batch, ...samples[0].x.shape];
    const joined = new values[0].constructor(values.reduce((size, each) => size + each.length, 0));
    values.reduce((at, each) => (joined.set(each, at), at + each.length), 0);
    const { dtype } = samples[0].x;
    samples.forEach(({ x, y }) => [x, y].forEach((tensor) => tensor.dispose()));
    const onHost = new gw.data.Tensor(joined, shape, { dtype });
    const gpu = PROBED.has(backend);
    const input = gpu ? await onHost.to(resource) : onHost;
    const { device } = getResource(resource);
    const probe = gpu ? device.allocate(device.byteLength("float32", 1)) : null;
    const once = async () => {
        const output = await model.predict(input);
        if (gpu) {
            output.dispose();
            const read = device.read(probe, "float32", 1);
            await device.submit();
            await read;
        } else {
            await output.data();
            output.dispose();
        }
    };
    for (const start = performance.now(); performance.now() - start < 3000;) {
        await once();
    }
    const times = [];
    for (let round = 0; round < 3; round++) {
        const start = performance.now();
        for (let k = 0; k < 20; k++) {
            await once();
        }
        times.push((performance.now() - start) / 20);
    }
    if (gpu) {
        device.free(probe);
        input.dispose();
    }
    onHost.dispose();
    return Math.min(...times);
}
