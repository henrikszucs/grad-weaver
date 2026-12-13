// The compile option `accumulate` of model.create() and model.import(): with "float32", every
// product of the model's graph sums its floats in float32, those of the gradients too
// (model/build/sums.js), and the model's steps are the interpreter's with those sums; a model file
// keeps what its products sum in, and import() with the option replaces it.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { isBatch } from "../../../src/core/graph/batch.js";
import { INTERNALS } from "../../../src/model/model.js";
import { Random } from "../../../src/core/random.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const PRODUCTS = new Set(["matmul", "matmulTransposed", "dense"]);
const sumsOf = (model) => model[INTERNALS]().built.graph.nodes.filter((node) => PRODUCTS.has(node.op)).map((node) => node.attrs.accumulate);

async function createModel(compile) {
    const input = new gw.layers.Input({ "shape": [12] });
    const hidden = new gw.layers.Dense({ "units": 9, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 7 }) }).connect(input);
    const scores = new gw.layers.Dense({ "units": 3, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 8 }) }).connect(hidden);
    return gw.model.create({
        "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }), compile
    });
}

test("compile.accumulate float32: every product of the model sums in float32, gradients too, and predictions are the interpreter's", async () => {
    const random = new Random(52, "model-sums");
    const model = await createModel({ "accumulate": "float32" });
    const plain = await createModel({});
    try {
        const sums = sumsOf(model);
        assert.ok(sums.length >= 4, `the passes' products and the gradients': ${sums.length}`);
        assert.ok(sums.every((sum) => sum === "float32"), sums.join(", "));
        assert.ok(sumsOf(plain).every((sum) => sum === "float64"), "the default");
        const x = new Tensor(Array.from({ "length": 5 * 12 }, () => random.normal() * 100), [5, 12]);
        const predicted = await model.predict(x);
        // The inference pass in the interpreter, with the model's weights.
        const { built } = model[INTERNALS]();
        const variables = new VariableStore(built.graph);
        for (const [name, tensor] of Object.entries(await model.getWeights())) {
            variables.set(name, tensor[VALUES]);
            tensor.dispose();
        }
        // The interpreter runs the whole graph: zeros for the inputs the prediction does not read
        // (the targets, the learning rate), at a batch of 5.
        const feeds = { [built.inputNames[0]]: x };
        for (const [name, value] of built.graph.inputs) {
            if (!(name in feeds)) {
                const shape = value.shape.map((size) => (isBatch(size) ? 5 : size));
                feeds[name] = new Tensor(new (getDType(value.dtype).array)(shape.reduce((a, b) => a * b, 1)), shape, { "dtype": value.dtype });
            }
        }
        const [expected] = run(built.graph, { feeds, "fetches": built.predict.fetches, variables });
        assertSameValues(predicted[VALUES], expected[VALUES], "prediction");
        [...Object.values(feeds), predicted, expected].forEach((tensor) => tensor.dispose());
    } finally {
        await model.dispose();
        await plain.dispose();
    }
});

test("a model file keeps what its products sum in, and import() with compile.accumulate replaces it", async () => {
    const model = await createModel({ "accumulate": "float32" });
    try {
        const bytes = await exportBytes(model);
        const loaded = await gw.model.import(bytes);
        assert.ok(sumsOf(loaded).every((sum) => sum === "float32"), "kept");
        await loaded.dispose();
        const replaced = await gw.model.import(bytes, { "compile": { "accumulate": "float64" } });
        assert.ok(sumsOf(replaced).every((sum) => sum === "float64"), "replaced");
        await replaced.dispose();
    } finally {
        await model.dispose();
    }
});
