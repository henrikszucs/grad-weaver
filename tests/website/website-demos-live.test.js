// The website's demos that show a network while it learns (docs/website/js/demos/fit-line.js and
// builder.js): what the page calculates itself for its pictures, a neuron's answers and the losses,
// must be what the model of GradWeaver calculates; and what the page tells the reader to try must
// come out as it says.

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import gw from "../../src/index.js";
import { ACTIVATIONS, answersOf, createNetwork, datasetOf, measured, OPTIMIZERS, putWeights, REGULARIZERS, weightsOf } from "../../docs/website/js/demos/builder-model.js";
import { exampleOf, START } from "../../docs/website/js/demos/builder-layout.js";
import { columnsOf, INPUTS, partsOf, pointsOf, PROBLEMS, SIDE } from "../../docs/website/js/demos/builder-problems.js";
import { bestLine, lineModel, lossOf, putLine, stepOf } from "../../docs/website/js/demos/fit-line-model.js";

let resource;
before(async () => {
    resource = await gw.backend.addResource({ "backend": "wasm" });
});
after(() => gw.backend.removeResource(resource));

const near = (actual, expected, most, message) => assert.ok(Math.abs(actual - expected) <= most, `${message}: ${actual}, not ${expected}`);

// A network for the settings of the page, trained for some epochs: its weights and measures.
async function trained(settings, epochs) {
    const { problem, noise, share, names, layers, activation, batch } = settings;
    const { kind } = PROBLEMS[problem];
    const parts = partsOf(pointsOf(problem, { noise }), share);
    const columns = parts.map((points) => columnsOf(points, names));
    const model = await createNetwork(gw, resource, { ...settings, "inputs": names.length, kind, "seed": 1, "rate": () => settings.rate });
    const dataset = datasetOf(gw, parts[0], columns[0], kind, batch);
    const measure = async () => {
        const weights = await weightsOf(model, layers.length + 1);
        return parts.map((points, index) => measured(answersOf(weights, activation, columns[index]).at(-1)[0], points, kind));
    };
    const history = [];
    for (const until of epochs) {
        await model.fit(dataset, { "epochs": until });
        history.push(await measure());
    }
    return { model, dataset, parts, columns, kind, history };
}

test("the builder's answers and losses are the model's, for every activation and kind of problem", async () => {
    for (const [index, activation] of Object.keys(ACTIVATIONS).entries()) {
        for (const problem of ["circle", "hills"]) {
            const settings = { ...START, problem, activation, "layers": [4, 3], "names": Object.keys(INPUTS), "optimizer": Object.keys(OPTIMIZERS)[index % 3], "rate": 0.003 };
            const { model, dataset, columns, history } = await trained(settings, [3]);
            const weights = await weightsOf(model, 3);
            const rows = columns[0][0].length;
            const input = new gw.data.Tensor(Float32Array.from({ "length": 7 * rows }, (_, at) => columns[0][at % 7][Math.floor(at / 7)]), [rows, 7]);
            const output = await model.predict(input);
            const expected = await output.data();
            answersOf(weights, activation, columns[0]).at(-1)[0].forEach((answer, row) => near(answer, expected[row], 1e-4 * Math.max(1, Math.abs(answer)), `${activation}, ${problem}, row ${row}`));
            const { losses } = await model.evaluate(dataset);
            near(history[0][0].loss, losses[0], 1e-4, `the loss of ${activation}, ${problem}`);
            input.dispose();
            output.dispose();
            await model.dispose();
        }
    }
});

test("the builder keeps the weights when it makes the model again", async () => {
    const settings = { "inputs": 2, "layers": [4, 2], "kind": "colors", "seed": 3, "rate": () => 0.03 };
    const first = await createNetwork(gw, resource, { ...settings, "activation": "tanh", "optimizer": "sgd", "regularizer": "none" });
    const weights = await weightsOf(first, 3);
    await first.dispose();
    for (const regularizer of Object.keys(REGULARIZERS)) {
        const second = await createNetwork(gw, resource, { ...settings, "seed": 4, "activation": "relu", "optimizer": "adam", regularizer });
        await putWeights(gw, second, weights);
        assert.deepEqual(await weightsOf(second, 3), weights);
        await second.dispose();
    }
});

test("every problem gives points in the square, the same each time, with values from -1 to 1", () => {
    for (const name of Object.keys(PROBLEMS).filter((each) => each !== "own")) {
        const points = pointsOf(name, { "noise": 0.8 });
        assert.deepEqual(points, pointsOf(name, { "noise": 0.8 }));
        assert.ok(points.every(({ x, y, value }) => Math.abs(x) <= SIDE && Math.abs(y) <= SIDE && Math.abs(value) <= 1), name);
        const [training, testing] = partsOf(points, 0.2);
        assert.deepEqual([training.length, testing.length], [60, 240]);
    }
});

test("what the builder says of its examples comes out so", async () => {
    const right = async (settings, epochs) => {
        const { model, history } = await trained(settings, epochs);
        await model.dispose();
        return history;
    };
    const [start, straight, squares, spiral, byHeart] = await Promise.all([
        right(START, [200]),
        right(exampleOf(0), [200]),
        right(exampleOf(1), [100]),
        right(exampleOf(2), [200]),
        right(exampleOf(3), [20, 380])
    ]);
    assert.ok(start[0][1].right > 0.97, "the network the page starts with learns the circle");
    assert.ok(straight[0][1].right < 0.7, "a straight border does not get the circle");
    assert.ok(squares[0][1].right > 0.97, "the squares make the circle easy");
    assert.ok(spiral[0][1].right > 0.85, "the spiral is learned");
    assert.ok(byHeart[1][0].loss < 0.7 * byHeart[0][0].loss, "by heart, the training loss falls");
    assert.ok(byHeart[1][1].loss > 1.2 * byHeart[0][1].loss, "and the test loss rises");
});

test("the line demo's steps arrive at the best line, and steps too long lose it", async () => {
    const points = Array.from({ "length": 14 }, (_, i) => [-3.4 + 6.8 * i / 13, 0.6 * (-3.4 + 6.8 * i / 13) + 0.4 + 0.5 * Math.sin(37.7 * (i + 1) ** 1.3)]);
    const best = bestLine(points);
    let rate = 0.03;
    const model = await lineModel(gw, resource, () => rate);
    await putLine(gw, model, { "w": -0.8, "b": 1.5 });
    // The first step is gradient descent's own.
    const slope = (of) => points.reduce((sum, [x, y]) => sum + 2 * (-0.8 * x + 1.5 - y) * of(x), 0) / points.length;
    let line = await stepOf(gw, model, points);
    near(line.w, -0.8 - rate * slope((x) => x), 1e-5, "w after a step");
    near(line.b, 1.5 - rate * slope(() => 1), 1e-5, "b after a step");
    for (let step = 1; step < 150; step++) {
        line = await stepOf(gw, model, points);
    }
    near(lossOf(points, line), lossOf(points, best), 5e-4, "the loss after 150 steps");
    // The learning rate may change while the model lives.
    rate = 0.3;
    await putLine(gw, model, { "w": -0.8, "b": 1.5 });
    for (let step = 0; step < 60 && lossOf(points, line) < 1e6; step++) {
        line = await stepOf(gw, model, points);
    }
    assert.ok(lossOf(points, line) >= 1e6, "0.3 is too long");
    assert.equal(bestLine([[1, 0], [1, 2]]), null, "points above each other have no best line");
    await model.dispose();
});
