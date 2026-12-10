// How fast a resource computes and how fast values reach it and come back, measured once per
// resource with steps of a few milliseconds: what decides where a model is cut
// (sections/partition.js). Through a model's replica, so that a GPU and another instance's
// resource are measured as they are used.

import { BATCH } from "../../core/graph/batch.js";
import { createBuilder } from "../../core/graph/builder.js";
import { Graph } from "../../core/graph/graph.js";
import { Tensor } from "../../core/tensor/index.js";
import { replicaOn } from "../replicas.js";

// The sides of the matrices multiplied, from the first on until a product takes long enough.
const SIDES = [64, 256, 1024, 2048];
const LONG_ENOUGH = 0.005;
// The values sent there and back for the bandwidth: 1 MiB of float32.
const SENT = 2 ** 18;
// What is assumed of a resource with too little memory to be measured.
const ASSUMED = { "speed": 1e9, "bandwidth": 1e9, "latency": 1e-4 };

const measured = new WeakMap();

// A model's parts, as a replica needs them, with a step "echo" that gives back its input plus one,
// and one product of matrices per side, made on the device from a vector of that length.
function probe() {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const steps = { "echo": { "fetches": [ops.add(ops.input("values", [BATCH], "float32"), 1)], "assigns": [] } };
    for (const side of SIDES) {
        const vector = ops.input(`vector${side}`, [side], "float32");
        const matrix = ops.mul(ops.reshape(vector, [side, 1]), ops.reshape(vector, [1, side]));
        steps[`product${side}`] = { "fetches": [ops.reduceSum(ops.matmul(matrix, matrix))], "assigns": [] };
    }
    return { graph, steps, "inputNames": ["values"] };
}

// The seconds a step takes, the better of two runs after the one that prepares it.
async function secondsOf(replica, step, name, length) {
    const tensor = new Tensor(new Float32Array(length).fill(0.5), [length], { "dtype": "float32" });
    let best = Infinity;
    try {
        for (let run = 0; run < 3; run++) {
            const start = performance.now();
            const results = await replica.run(step, { "feeds": { [name]: tensor }, "variables": replica.variables });
            const seconds = (performance.now() - start) / 1000;
            results.forEach((result) => result.dispose());
            best = run === 0 ? best : Math.min(best, seconds);
        }
    } finally {
        tensor.dispose();
    }
    return Math.max(best, 1e-7);
}

async function measure(resource) {
    const built = probe();
    const replica = replicaOn(built, resource, {}, Object.keys(built.steps));
    const found = { ...ASSUMED };
    try {
        await replica.ready?.();
        found.latency = await secondsOf(replica, "echo", "values", 1);
        for (const side of SIDES) {
            const seconds = await secondsOf(replica, `product${side}`, `vector${side}`, side);
            found.speed = side ** 3 / Math.max(seconds - found.latency, seconds / 10);
            if (seconds - found.latency > LONG_ENOUGH) {
                break;
            }
        }
        found.bandwidth = 2 * SENT * 4 / Math.max(await secondsOf(replica, "echo", "values", SENT) - found.latency, 1e-6);
    } catch (error) {
        // With little memory, what was measured before counts, and the rest is assumed.
        if (error?.name !== "OutOfMemoryError") {
            throw error;
        }
    } finally {
        replica.dispose();
    }
    return found;
}

/**
 * A resource's { speed, bandwidth, latency }: multiply-adds per second, bytes per second to it and
 * back, and the seconds of the smallest step. Measured the first time it is asked for.
 */
export function measureResource(resource, device) {
    if (!measured.has(device)) {
        const pending = measure(resource);
        measured.set(device, pending);
        // A failure is not kept: the resource may have been busy, or lost.
        pending.catch(() => measured.delete(device));
    }
    return measured.get(device);
}
