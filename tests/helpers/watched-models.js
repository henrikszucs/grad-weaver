// Models whose validation loss goes as a test says, epoch by epoch, for fit()'s options
// `earlyStopping` and `reduceOnPlateau`: on one resource, on several, in sections, on another
// instance and on a GPU. Free of Node.

import gw from "../../src/index.js";
import { waveSamples } from "./models.js";
import { freeAll, numbersOf, predictionsOf, weightsDataset, weightsModel } from "./weight-models.js";

const samples = waveSamples(8);

/**
 * Validation data for weightsModel() whose targets are `offsets[epoch]` away from those of its
 * samples: the model's outputs are small, so the loss is near the offset's square.
 */
export function scriptedValidation(offsets) {
    let loaded = 0;
    const dataset = new gw.data.Dataset(async ({ x, y }) => {
        const offset = offsets[Math.floor(loaded++ / samples.length)];
        return { "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y.map((value) => value + offset), [2]) };
    }, { "batch": 4 });
    dataset.add(...samples);
    return dataset;
}

/**
 * Trains a model whose third epoch is the best, with a patience of 2, and resolves to
 * { epochs, equal, moved }: the epochs it ran, pairs [what, best, after] that must be equal, number
 * for number (what the model was after its third epoch, and what fit() left), and [what, last,
 * after] in `moved`, which must not (what it was after its last). `options` are weightsModel()'s.
 */
export async function bestWeightsRestored(options) {
    const model = await weightsModel(options);
    const stateOf = async () => {
        const weights = await model.getWeights({ "weights": "master" });
        const numbers = await numbersOf(weights);
        freeAll(weights);
        return { ...numbers, "predictions": await predictionsOf(model), "evaluation": Object.values(await model.evaluate(weightsDataset())).flat() };
    };
    const states = [];
    const history = await model.fit(weightsDataset(), {
        "epochs": 8,
        "validationData": scriptedValidation([40, 30, 10, 20, 30, 40, 50, 60]),
        "earlyStopping": { "patience": 2 },
        "callbacks": { "onEpochEnd": async () => states.push(await stateOf()) }
    });
    const after = await stateOf();
    await model.dispose();
    const pairs = (state) => Object.keys(after).map((what) => [what, state[what], after[what]]);
    return { "epochs": history.length, "equal": pairs(states[2]), "moved": pairs(states.at(-1)) };
}
