// The losses against Keras's own: each one's value per sample, from the same outputs and targets in
// float32, through Keras's loss classes without reduction (the mean over a sample's other
// positions taken here, as GradWeaver's losses take it). Where a loss takes what Keras's takes in
// another form, the script converts it: Poisson's log rates become rates. One Python run computes
// every case, since Keras takes a while to load. Skipped where no Python has Keras and
// TensorFlow, as on CI, which does not install them.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../src/index.js";
import { Random } from "../src/core/random.js";
import { assertClose, evaluate, newGraph } from "./helpers.js";
import { findPython } from "./python.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

// A case: { kind, options, yTrue, yPred, shape, rates }: Keras's loss class and its options, the
// values (flat, float32) and the shape of a batch, and whether the outputs are log rates.
const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
results = []
for case in json.load(open(sys.argv[1])):
    shape = case["shape"]
    y_true = np.array(case["yTrue"], dtype="float32").reshape(shape)
    y_pred = np.array(case["yPred"], dtype="float32").reshape(shape)
    if case["rates"]:
        y_pred = np.exp(y_pred)
    loss = getattr(keras.losses, case["kind"])(reduction=None, **case["options"])
    values = np.asarray(loss(y_true, y_pred), dtype="float64")
    results.append(values.reshape(shape[0], -1).mean(axis=1).tolist())
print(json.dumps(results))
`;

function inKeras(cases) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "cases.json")], { "encoding": "utf8", "timeout": 300000, "maxBuffer": 1 << 26 });
        if (run.status !== 0) {
            throw new Error(`Keras failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout.trim().split("\n").at(-1));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

const random = new Random(11, "keras-losses");
// Values of a batch of `shape`, each from `draw()`, rounded to float32.
const valuesOf = (shape, draw) => Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => Math.fround(draw()));
const spread = (scale) => () => (random.uniform() * 2 - 1) * scale;
// Away from 0 by at least 0.2, either sign: targets that MAPE divides by.
const awayFromZero = () => (random.uniform() < 0.5 ? -1 : 1) * (0.2 + 2 * random.uniform());
const counts = () => Math.floor(random.uniform() * 6);

// The cases: GradWeaver's loss and options, Keras's and options, the shape of a batch, how its
// targets and outputs are drawn, and whether the outputs are log rates (Poisson).
const LOSSES = [
    ["MeanSquaredError", {}, "MeanSquaredError", {}, [4, 3], spread(2), spread(2)],
    ["MeanAbsoluteError", {}, "MeanAbsoluteError", {}, [4, 3], spread(2), spread(2)],
    ["MeanAbsoluteError", {}, "MeanAbsoluteError", {}, [3, 2, 4], spread(2), spread(2)],
    ["Huber", {}, "Huber", {}, [4, 3], spread(3), spread(3)],
    ["Huber", { "delta": 0.4 }, "Huber", { "delta": 0.4 }, [3, 2, 4], spread(1), spread(1)],
    ["LogCosh", {}, "LogCosh", {}, [4, 3], spread(5), spread(5)],
    ["MeanSquaredLogarithmicError", {}, "MeanSquaredLogarithmicError", {}, [4, 3], spread(4), spread(4)],
    ["MeanAbsolutePercentageError", {}, "MeanAbsolutePercentageError", {}, [4, 3], awayFromZero, spread(2)],
    ["CosineSimilarity", {}, "CosineSimilarity", {}, [4, 3], spread(2), spread(2)],
    ["CosineSimilarity", { "axis": 1 }, "CosineSimilarity", { "axis": 1 }, [3, 2, 4], spread(2), spread(2)],
    ["Poisson", {}, "Poisson", {}, [4, 3], counts, spread(2), true]
].map(([ours, options, kind, kerasOptions, shape, drawTarget, drawOutput, rates = false]) => ({
    ours, options, kind, "kerasOptions": kerasOptions, shape, "yTrue": valuesOf(shape, drawTarget), "yPred": valuesOf(shape, drawOutput), rates
}));

// GradWeaver's loss per sample, in float32, in the interpreter.
async function oursOf({ ours, options, shape, yTrue, yPred }) {
    const { graph, ops } = newGraph();
    const values = new gw.losses[ours](options).call(ops.input("yTrue", shape, "float32"), ops.input("yPred", shape, "float32"), ops);
    const [result] = await evaluate(graph, [values], { "feeds": { "yTrue": [yTrue, shape, "float32"], "yPred": [yPred, shape, "float32"] } });
    return result.values;
}

test("the losses compute what Keras's own do", { "skip": problem ?? false }, async () => {
    const results = inKeras(LOSSES.map(({ kind, kerasOptions, shape, yTrue, yPred, rates }) => ({ kind, "options": kerasOptions, shape, yTrue, yPred, rates })));
    for (const [index, loss] of LOSSES.entries()) {
        // Both in float32, Keras's in its own order of operations: within float32 precision.
        assertClose(await oursOf(loss), results[index], 1e-5);
    }
});
