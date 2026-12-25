// Edge cases of the losses, metrics and optimizers. Each a fixed bug.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { updatesOf } from "../../helpers/optimizer-steps.js";

// A model that gives its input, of `dtype`, back: its loss and metrics on `samples` of x and y.
async function measured({ losses, metrics = [], samples, shape, dtype }) {
    const input = new gw.layers.Input({ shape, dtype });
    const model = await gw.model.create({ "inputs": [input], "outputs": [input], losses, metrics, "optimizer": new gw.optimizers.Adam() });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, shape, { dtype }), "y": new gw.data.Tensor(y, shape, { dtype }) }), { "batch": 2 });
    dataset.add(...samples);
    try {
        return await model.evaluate(dataset);
    } finally {
        await model.dispose();
    }
}

// A fixed bug: the smallest norm's square, 1e-14, is 0 in float16, so a zero vector's cosine was
// 0 times Infinity.
test("CosineSimilarity of a float16 output: a zero vector gives 0, a small one its direction", async () => {
    for (const dtype of ["float16", "bfloat16", "float32"]) {
        const { losses } = await measured({ "losses": [new gw.losses.CosineSimilarity()], "samples": [{ "x": [0, 0, 0], "y": [1, 2, 3] }, { "x": [1e-4, 0, 0], "y": [1, 0, 0] }], "shape": [3], dtype });
        assert.ok(Math.abs(losses[0] + 0.5) < 1e-3, `${dtype}: ${losses[0]}`);
    }
});

// A fixed bug: the MeanAbsoluteError metric summed a batch in the output's dtype: Infinity in
// float16 from 65,504 on, and rounded to 8 bits in bfloat16.
test("the MeanAbsoluteError metric of a 16-bit output sums a batch in float32", async () => {
    const samples = [0, 1].map(() => ({ "x": new Array(300).fill(300), "y": new Array(300).fill(100) }));
    for (const dtype of ["float16", "bfloat16", "float32"]) {
        const { metrics } = await measured({ "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError()], samples, "shape": [300], dtype });
        assert.equal(metrics[0], 200, dtype);
    }
});

// A fixed bug: for a gradient that stays the same, v - a * a as rounded falls below 0, and its
// root made the weight NaN (from step 136 here).
test("centered RMSprop keeps a weight finite where the gradient stays the same", async () => {
    const steps = Array.from({ "length": 300 }, () => ({ "gradients": [[1000, -1000, 1000 / 3]], "learningRate": 0.001 }));
    const after = await updatesOf(new gw.optimizers.RMSprop({ "centered": true }), [{ "name": "w", "shape": [3], "values": [1, 1, 1] }], steps);
    assert.ok(after.every((values) => values.get("w").every(Number.isFinite)));
});
