// GPU cases: gw.ops.Computation on a GPU (src/ops/eager/). A Computation of tensors on the GPU runs
// there and gives its results there, the CPU's within float32; numbers that change compile
// nothing; tensors on the host are moved to the resource it names; tensors on two places are
// refused; Stable Diffusion's DDIM step runs where the U-Net's outputs are; it holds nothing of its
// inputs and results between runs, and lets go of its steps when the resource goes; its gradients
// (ops.gradients) are the CPU's, a second derivative too, and a training loop of one Computation a
// step trains as on the CPU. They run on the backend of the devices they are given
// (`devices.backend`, default gpuBackend's: "webgpu", or "vulkan" and "cuda", which run them too),
// so that the WebGL cases run them too.

import gw from "../../../src/index.js";
import { STEPS } from "../../../src/ops/eager/computation.js";
import { agree, caseList, check, gpuBackend, rejects, same } from "./checks.js";

export const { cases, add } = caseList();

const { Computation } = gw.ops;
const { Tensor } = gw.data;

// Runs `work(resource)` on a new resource of the cases' backend, removed afterwards.
async function onNewResource(devices, work) {
    const resource = await gw.backend.addResource({ "backend": devices.backend ?? gpuBackend.name, "options": devices.options ?? {} });
    try {
        return await work(resource);
    } finally {
        await gw.backend.removeResource(resource).catch(() => {});
    }
}

// Numbers from a seed, in [-1, 1).
function numbers(count, seed) {
    let state = seed;
    return Float32Array.from({ "length": count }, () => {
        state = (state * 1103515245 + 12345) % 2147483648;
        return 2 * (state / 2147483648) - 1;
    });
}

// The values of `tensors` (a tensor or an array of them), each disposed.
async function valuesOf(tensors) {
    const list = Array.isArray(tensors) ? tensors : [tensors];
    const values = await Promise.all(list.map(async (tensor) => Array.from(await tensor.data())));
    list.forEach((tensor) => tensor.dispose());
    return values;
}

add("a Computation of tensors on a GPU runs there, as on the CPU, and numbers that change compile nothing", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const call = (ops, x, y, scale) => [ops.add(ops.mul(x, scale), ops.exp(y)), ops.reduceSum(ops.mul(x, y), [1]), ops.matmul(x, ops.transpose(y, [1, 0]))];
        const hostX = new Tensor(numbers(48, 7), [6, 8]);
        const hostY = new Tensor(numbers(48, 11), [6, 8]);
        const x = await hostX.to(resource);
        const y = await hostY.to(resource);
        const onCpu = new Computation({ call });
        const onGpu = new Computation({ call });
        try {
            for (const scale of [0.5, -2, 3.25]) {
                const results = await onGpu.run([x, y, scale]);
                results.forEach((result, k) => check(result.resource === resource, `result ${k} is on the resource, not ${result.resource}`));
                const actual = await valuesOf(results);
                const expected = await valuesOf(await onCpu.run([hostX, hostY, scale]));
                actual.forEach((values, k) => agree(values, expected[k], "float32", 1e-5, `result ${k}, scale ${scale}`));
            }
            same(onGpu[STEPS].size, 1, "steps compiled for three numbers");
        } finally {
            [hostX, hostY, x, y].forEach((tensor) => tensor.dispose());
            onCpu.dispose();
            onGpu.dispose();
        }
    });
});

add("a Computation on a GPU resource moves tensors on the host there, and refuses tensors on two places unless it names one", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const host = new Tensor([1, 2, 3, 4], [4]);
        const there = await host.to(resource);
        const named = new Computation({ "call": (ops, a, b) => ops.sub(ops.mul(a, b), 1), resource });
        const unnamed = new Computation({ "call": (ops, a, b) => ops.sub(ops.mul(a, b), 1) });
        try {
            for (const inputs of [[host, host], [host, there], [there, there]]) {
                const result = await named.run(inputs);
                check(result.resource === resource, `the result is on the resource, not ${result.resource}`);
                same((await valuesOf(result))[0], [0, 3, 8, 15], "a * b - 1");
            }
            await rejects(unnamed.run([host, there]), (error) => error instanceof TypeError && error.message.includes(`the host and resource "${resource}"`), "tensors on two places");
        } finally {
            [host, there].forEach((tensor) => tensor.dispose());
            named.dispose();
            unnamed.dispose();
        }
    });
});

// The Stable Diffusion example's sampler step, on its latents (4 x 64 x 64): what it computes in
// JavaScript on the values read back, as one step where the U-Net's outputs are.
add("Stable Diffusion's DDIM step as a Computation on a GPU gives what the example computes in JavaScript", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const shape = [1, 4, 64, 64];
        const count = 4 * 64 * 64;
        const values = [numbers(count, 3), numbers(count, 5), numbers(count, 9)];
        const [latents, noise, wanted] = await Promise.all(values.map((data) => new Tensor(data, shape).to(resource)));
        const ddim = new Computation({
            "call": (ops, l, n, w, now, then) => {
                const guided = ops.add(n, ops.mul(ops.sub(w, n), 7.5));
                const clean = ops.div(ops.sub(l, ops.mul(ops.sqrt(ops.sub(1, now)), guided)), ops.sqrt(now));
                return ops.add(ops.mul(ops.sqrt(then), clean), ops.mul(ops.sqrt(ops.sub(1, then)), guided));
            }
        });
        try {
            for (const [now, then] of [[0.6, 0.7], [0.7, 0.8]]) {
                const next = await ddim.run([latents, noise, wanted, now, then]);
                check(next.resource === resource, `the next latents are on the resource, not ${next.resource}`);
                const expected = values[0].map((value, index) => {
                    const guided = values[1][index] + 7.5 * (values[2][index] - values[1][index]);
                    const clean = (value - Math.sqrt(1 - now) * guided) / Math.sqrt(now);
                    return Math.sqrt(then) * clean + Math.sqrt(1 - then) * guided;
                });
                agree((await valuesOf(next))[0], Array.from(expected), "float32", 1e-4, `the step from ${now} to ${then}`);
            }
            same(ddim[STEPS].size, 1, "steps compiled for two steps of the sampler");
        } finally {
            [latents, noise, wanted].forEach((tensor) => tensor.dispose());
            ddim.dispose();
        }
    });
});

add("a Computation on a GPU holds nothing of its inputs and results between runs, and lets go of its steps when the resource goes", async (devices) => {
    const size = 1 << 16;
    let computation = null;
    await onNewResource(devices, async (resource) => {
        const x = await new Tensor(new Float32Array(size).fill(0.25), [size]).to(resource);
        computation = new Computation({ "call": (ops, v) => ops.sqrt(v) });
        try {
            const before = gw.memory().bytes[resource] ?? 0;
            for (let run = 0; run < 3; run++) {
                (await computation.run([x])).dispose();
            }
            const held = (gw.memory().bytes[resource] ?? 0) - before;
            // A result takes 4 bytes a value, 262,144 bytes.
            check(held < 4096, `its kept step holds ${held} bytes`);
            same(computation[STEPS].size, 1, "steps kept");
        } finally {
            x.dispose();
        }
    });
    same(computation[STEPS].size, 0, "steps kept once the resource is removed");
    computation.dispose();
});

// A network of two layers, its loss a softmax's cross-entropy over 8 samples of 3 classes, and its
// inputs on the host: [x, w1, b1, w2, labels].
const network = (ops, x, w1, b1, w2, labels) => {
    const scores = ops.logSoftmax(ops.matmul(ops.tanh(ops.add(ops.matmul(x, w1), b1)), w2), -1);
    return ops.reduceMean(ops.neg(ops.reduceSum(ops.mul(scores, labels), [1])));
};
const networkInputs = () => [
    new Tensor(numbers(32, 13), [8, 4]),
    new Tensor(numbers(20, 17), [4, 5]),
    new Tensor(numbers(5, 19), [5]),
    new Tensor(numbers(15, 23), [5, 3]),
    new Tensor(Array.from({ "length": 24 }, (_, index) => (index % 3 === Math.floor(index / 3) % 3 ? 1 : 0)), [8, 3])
];

add("gradients taken in a Computation on a GPU agree with the CPU's, a second derivative too, and stay on the resource", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const call = (ops, x, w1, b1, w2, labels) => {
            const loss = network(ops, x, w1, b1, w2, labels);
            const gradients = ops.gradients(loss, [x, w1, b1, w2]);
            return [loss, ...gradients, ...ops.gradients(ops.reduceSum(ops.square(gradients[1])), [w1])];
        };
        const hosts = networkInputs();
        const there = await Promise.all(hosts.map((tensor) => tensor.to(resource)));
        const onCpu = new Computation({ call });
        const onGpu = new Computation({ call });
        try {
            const results = await onGpu.run(there);
            results.forEach((result, k) => check(result.resource === resource, `result ${k} is on the resource, not ${result.resource}`));
            const actual = await valuesOf(results);
            const expected = await valuesOf(await onCpu.run(hosts));
            actual.forEach((values, k) => agree(values, expected[k], "float32", 1e-4, `result ${k}`));
        } finally {
            [...hosts, ...there].forEach((tensor) => tensor.dispose());
            onCpu.dispose();
            onGpu.dispose();
        }
    });
});

add("a training loop of one Computation a step, its weights on a GPU, trains as on the CPU", async (devices) => {
    await onNewResource(devices, async (resource) => {
        // The loss, and the weights after a step of gradient descent: the next step's inputs.
        const call = (ops, x, labels, rate, w1, b1, w2) => {
            const weights = [w1, b1, w2];
            const loss = network(ops, x, w1, b1, w2, labels);
            const gradients = ops.gradients(loss, weights);
            return [loss, ...weights.map((weight, k) => ops.sub(weight, ops.mul(gradients[k], rate)))];
        };
        const train = async (computation, [x, w1, b1, w2, labels]) => {
            let weights = [w1, b1, w2];
            const losses = [];
            for (let step = 0; step < 20; step++) {
                const [loss, ...next] = await computation.run([x, labels, 0.5, ...weights]);
                losses.push((await valuesOf(loss))[0][0]);
                if (step > 0) {
                    weights.forEach((weight) => weight.dispose());
                }
                weights = next;
            }
            return { losses, "weights": await valuesOf(weights) };
        };
        const hosts = networkInputs();
        const there = await Promise.all(hosts.map((tensor) => tensor.to(resource)));
        const onCpu = new Computation({ call });
        const onGpu = new Computation({ call });
        try {
            const actual = await train(onGpu, there);
            const expected = await train(onCpu, hosts);
            check(actual.losses[19] < 0.8 * actual.losses[0], `the loss went from ${actual.losses[0]} to ${actual.losses[19]}`);
            agree(actual.losses, expected.losses, "float32", 1e-4, "the losses");
            actual.weights.forEach((values, k) => agree(values, expected.weights[k], "float32", 1e-4, `weight ${k} after 20 steps`));
            same(onGpu[STEPS].size, 1, "steps compiled for 20 steps");
        } finally {
            [...hosts, ...there].forEach((tensor) => tensor.dispose());
            onCpu.dispose();
            onGpu.dispose();
        }
    });
});
