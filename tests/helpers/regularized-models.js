// A small model whose weights have regularizers, for the tests on one resource, on several and on a
// GPU: free of Node.

import gw from "../../src/index.js";
import { agree, check } from "../cases/webgpu/checks.js";
import { arrayDataset, waveSamples } from "./models.js";
import { freeAll, numbersOf } from "./weight-models.js";

const waves = () => arrayDataset(waveSamples(24), { "batch": 8 });

/**
 * A model of 8 inputs and 2 outputs, two Dense layers, with L2, L1 and L1L2 of its weights, or with
 * `regularized` false none. `options` are model.create()'s.
 */
export function regularizedModel({ regularized = true, ...options } = {}) {
    const { L1, L1L2, L2 } = gw.regularizers;
    const of = (seed, regularizers) => ({ "kernelInitializer": new gw.initializers.GlorotUniform({ seed }), ...(regularized ? regularizers : {}) });
    const input = new gw.layers.Input({ "name": "x", "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 6, "activation": "tanh", ...of(1, { "kernelRegularizer": new L2({ "l2": 0.02 }), "biasRegularizer": new L1L2({ "l1": 0.001, "l2": 0.01 }) }) }).connect(input);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, ...of(2, { "kernelRegularizer": new L1({ "l1": 0.01 }) }) }).connect(hidden);
    return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }), ...options });
}

/** Trains such a model, and resolves to its losses and its weights, as kept, in one array. */
export async function trainRegularized(model, epochs = 3) {
    const logs = await model.fit(waves(), { epochs });
    const weights = await model.getWeights({ "weights": "master" });
    const numbers = await numbersOf(weights);
    freeAll(weights);
    return [...logs.flatMap(({ losses }) => losses.train), ...Object.values(numbers).flat()];
}

/** Checks that a GPU (a resource) trains such a model as the CPU does, its terms on the GPU. */
export async function regularizedTrainingAgrees(cpu, gpu) {
    const results = [];
    for (const resource of [cpu, gpu]) {
        const model = await regularizedModel({ "resources": [resource] });
        results.push(await trainRegularized(model));
        const hosted = model.plan().nodes.filter(({ layer, kernel }) => resource === gpu && ["hidden", "scores"].includes(layer) && /^(js|wasm)\./.test(kernel));
        check(hosted.length === 0, `on the host: ${hosted.map(({ layer, op }) => `${layer} ${op}`).join(", ")}`);
        await model.dispose();
    }
    agree(results[1], results[0], "float64", 1e-4, "losses and weights");
}
