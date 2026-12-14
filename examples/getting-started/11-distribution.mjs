// Three ways to use several devices for one model:
//   1. replicas, training: each holds the whole model, and a slower one trains on fewer batches
//   2. replicas, evaluation: each batch goes to a device that is free
//   3. sections: each holds a part of a model that is too large for any one of them
// The devices here are the CPU, twice, so that this runs anywhere. A GPU ("webgpu") or another
// machine's device ("remote", see 05-distributed/) is used in the same way.
//
// Run it:  node examples/getting-started/11-distribution.mjs

import gw from "gradweaver";

// Made-up samples: 64 numbers, and which of four groups of them has the largest sum.
const dataset = new gw.data.Dataset(async ({ x, y }) => ({
    "x": new gw.data.Tensor(x, [64]),
    "y": new gw.data.Tensor(y, [4])
}), { "batch": 64 });
for (let i = 0; i < 2048; i++) {
    const x = Array.from({ "length": 64 }, (_, k) => Math.sin(i * 1.37 + k * k * 0.11));
    const sums = [0, 1, 2, 3].map((group) => x.slice(16 * group, 16 * group + 16).reduce((sum, value) => sum + value, 0));
    dataset.add({ x, "y": sums.map((sum) => (sum === Math.max(...sums) ? 1 : 0)) });
}

function createModel(resources, distribution) {
    const input = new gw.layers.Input({ "shape": [64] });
    let value = input;
    for (let index = 1; index <= 4; index++) {
        value = new gw.layers.Dense({ "name": `hidden${index}`, "units": 256, "activation": "relu" }).connect(value);
    }
    const output = new gw.layers.Dense({ "name": "scores", "units": 4 }).connect(value);
    return gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.CategoricalAccuracy()],
        "optimizer": new gw.optimizers.Adam(),
        resources,
        distribution
    });
}

// 1. Each device trains whole batches on its own, whichever is free taking the next, and the
// weights are averaged after every round of them (syncEvery "auto": as many batches as the
// exchange of the weights allows). { mode: "replicas", syncEvery: 1 } shares every batch instead.
await gw.backend.addResource({ "id": "fast", "backend": "wasm" });
await gw.backend.addResource({ "id": "slow", "backend": "js" });
const replicas = await createModel(["fast", "slow"], "replicas");
await replicas.fit(dataset, { "epochs": 2 });
for (const { resource, jobs = 0, syncEvery } of replicas.distribution().resources) {
    console.log(`${resource}: trained ${jobs} batches, in rounds of ${syncEvery} per device`);
}

// 2. The same model evaluates: whichever device is free gets the next batch.
const { metrics } = await replicas.evaluate(dataset);
console.log(`accuracy ${metrics[0].toFixed(3)}; batches evaluated: ${replicas.distribution().resources.map(({ resource, jobs }) => `${resource} ${jobs}`).join(", ")}`);
await replicas.dispose();

// 3. Two devices that may use 4 MB each. The weights, what Adam remembers of them, and a step's
// values take more than that together, so neither could train this model alone.
await gw.backend.addResource({ "id": "card1", "backend": "wasm", "memory": "4MB" });
await gw.backend.addResource({ "id": "card2", "backend": "wasm", "memory": "4MB" });
try {
    const alone = await createModel(["card1"]);
    await alone.fit(dataset, { "epochs": 1 }).finally(() => alone.dispose());
} catch (error) {
    if (!(error instanceof gw.errors.OutOfMemoryError)) {
        throw error;
    }
    console.log(`on one card: ${error.message}`);
}
// "batch" is the batch size its memory is planned for.
const sections = await createModel(["card1", "card2"], { "mode": "sections", "batch": 64 });
for (const { resource, layers = [], memory = 0 } of sections.distribution().resources) {
    console.log(`${resource}: ${layers.join(", ")} (${(memory / 2 ** 20).toFixed(1)} MB)`);
}
const history = await sections.fit(dataset, { "epochs": 2 });
console.log(`on two cards: accuracy ${history[1].metrics.train[0].toFixed(3)}`);
await sections.dispose();
