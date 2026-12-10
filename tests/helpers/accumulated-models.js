// Models that accumulate gradients over several batches (the optimizer's accumulationSteps), for
// the tests on one resource, on several, on another instance and on a GPU: free of Node.

import gw from "../../src/index.js";
import { arrayDataset, waveSamples } from "./models.js";
import { freeAll, numbersOf } from "./weight-models.js";

/**
 * Trains a model of 8 inputs and 2 outputs (two Dense layers from seeds) on `count` samples in
 * batches of `batch`, its optimizer adding `steps` batches up for an update, and resolves to
 * { weights, history }: its weights (numbers by name, the masters) and fit()'s logs.
 * `optimizer(options)` makes the optimizer from { accumulationSteps }; `options` are
 * model.create()'s own.
 */
export async function trainAccumulated({ steps = 1, batch = 8, count = 32, epochs = 3, optimizer = (given) => new gw.optimizers.Adam({ "learningRate": 0.02, ...given }), ...options } = {}) {
    const input = new gw.layers.Input({ "name": "values", "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 6, "activation": "tanh", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 1 }) }).connect(input);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 2 }) }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": optimizer(steps === 1 ? {} : { "accumulationSteps": steps }), ...options
    });
    const history = await model.fit(arrayDataset(waveSamples(count), { batch }), { epochs });
    const kept = await model.getWeights({ "weights": "master" });
    const weights = await numbersOf(kept);
    freeAll(kept);
    await model.dispose();
    return { weights, history };
}

/**
 * Trains on a GPU resource with 4 batches of 8 to an update, and on the CPU with 4 to an update and
 * with one batch of 32: the three agree within float32 rounding. `check(condition, message)`
 * reports a failure.
 */
export async function accumulatedTrainingAgrees(cpu, gpu, check) {
    const onGpu = await trainAccumulated({ "steps": 4, "resources": [gpu] });
    const onCpu = await trainAccumulated({ "steps": 4, "resources": [cpu] });
    const large = await trainAccumulated({ "batch": 32, "resources": [cpu] });
    for (const [what, other] of [["the CPU's", onCpu], ["one batch of 32's", large]]) {
        for (const [name, values] of Object.entries(other.weights)) {
            const close = values.every((value, index) => Math.abs(onGpu.weights[name][index] - value) <= 1e-4 * Math.max(1, Math.abs(value)));
            check(close, `${name} on the GPU: ${onGpu.weights[name]}, not ${what} ${values}`);
        }
    }
}
