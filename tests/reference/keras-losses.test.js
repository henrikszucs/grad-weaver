// The losses against Keras's own: each one's value per sample, from the same outputs and targets in
// float32, through Keras's loss classes without reduction (the mean over a sample's other
// positions taken here, as GradWeaver's losses take it). Where a loss takes what Keras's takes in
// another form, the script converts it: Poisson's log rates become rates, KLDivergence's scores
// probabilities (softmax), and class numbers one-hot rows for a loss Keras has only of those;
// Keras takes scores itself where it can (from_logits). Dice and Tversky give Keras the axes of a
// sample, since its default takes the whole batch. One Python run computes every case, since
// Keras takes a while to load. Skipped where no Python has Keras and TensorFlow, as on CI, which
// does not install them.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";
import { assertClose, evaluate, newGraph } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

// A case: { kind, options, yTrue, yPred, shape, convert, classes }: Keras's loss class and its
// options, the values (flat, float32) and the shape of a batch's outputs; how its outputs are
// converted ("exp", "softmax" or null); and whether its targets are class numbers, one per row of
// scores, given to Keras as they are ("numbers") or one-hot ("oneHot"), or values of the outputs'
// shape (null). An option given as a list is a tuple in Keras (axes).
const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
results = []
for case in json.load(open(sys.argv[1])):
    shape = case["shape"]
    y_pred = np.array(case["yPred"], dtype="float32").reshape(shape)
    if case["classes"]:
        y_true = np.array(case["yTrue"], dtype="int32").reshape(shape[:-1])
        if case["classes"] == "oneHot":
            y_true = np.eye(shape[-1], dtype="float32")[y_true]
    else:
        y_true = np.array(case["yTrue"], dtype="float32").reshape(shape)
    if case["convert"] == "exp":
        y_pred = np.exp(y_pred)
    elif case["convert"] == "softmax":
        e = np.exp(y_pred.astype("float64") - y_pred.max(axis=-1, keepdims=True))
        y_pred = (e / e.sum(axis=-1, keepdims=True)).astype("float32")
    options = {key: tuple(value) if isinstance(value, list) else value for key, value in case["options"].items()}
    loss = getattr(keras.losses, case["kind"])(reduction=None, **options)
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
// How the values of a batch of `shape` are drawn, each rounded to float32: each(draw) draws
// every value; oneHot and distributions rows of the last axis; classNumbers one per row.
const each = (draw) => (shape) => Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => Math.fround(draw()));
const rows = (shape, row) => Array.from({ "length": shape.slice(0, -1).reduce((a, b) => a * b, 1) }, () => row(shape.at(-1))).flat();
const oneHot = (shape) => rows(shape, (classes) => {
    const values = new Array(classes).fill(0);
    values[Math.floor(random.uniform() * classes)] = 1;
    return values;
});
// Probabilities that add up to 1, one of them 0 now and then (a term that counts as 0).
const distributions = (shape) => rows(shape, (classes) => {
    const weights = Array.from({ "length": classes }, () => (random.uniform() < 0.2 ? 0 : 0.1 + random.uniform()));
    const total = weights.reduce((a, b) => a + b, 0);
    return weights.map((weight) => Math.fround(weight / total));
});
const classNumbers = (shape) => rows(shape, (classes) => [Math.floor(random.uniform() * classes)]);
const spread = (scale) => each(() => (random.uniform() * 2 - 1) * scale);
// Away from 0 by at least 0.2, either sign: targets that MAPE divides by.
const awayFromZero = each(() => (random.uniform() < 0.5 ? -1 : 1) * (0.2 + 2 * random.uniform()));
const counts = each(() => Math.floor(random.uniform() * 6));
const yesNo = each(() => (random.uniform() < 0.5 ? 0 : 1));
const signs = each(() => (random.uniform() < 0.5 ? -1 : 1));
const probabilities = each(() => 0.02 + 0.96 * random.uniform());

// The cases: GradWeaver's loss and options, Keras's and options, the shape of a batch, how its
// targets and outputs are drawn, and how Keras takes them ({ convert, classes }, as in SCRIPT).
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
    ["Poisson", {}, "Poisson", {}, [4, 3], counts, spread(2), { "convert": "exp" }],
    ["SoftmaxCrossEntropy", { "labelSmoothing": 0.1 }, "CategoricalCrossentropy", { "from_logits": true, "label_smoothing": 0.1 }, [4, 5], distributions, spread(3)],
    ["SoftmaxCrossEntropy", { "labelSmoothing": 0.3 }, "CategoricalCrossentropy", { "from_logits": true, "label_smoothing": 0.3 }, [3, 2, 4], oneHot, spread(3)],
    ["SparseSoftmaxCrossEntropy", { "labelSmoothing": 0.2 }, "SparseCategoricalCrossentropy", { "from_logits": true, "label_smoothing": 0.2 }, [4, 5], classNumbers, spread(3), { "classes": "numbers" }],
    ["BinaryCrossEntropy", { "labelSmoothing": 0.2 }, "BinaryCrossentropy", { "from_logits": true, "label_smoothing": 0.2 }, [4, 3], yesNo, spread(4)],
    // Keras takes a target of 0 as 1e-7, where its term here is 0: about 2e-6 apart.
    ["KLDivergence", {}, "KLDivergence", {}, [4, 5], distributions, spread(2), { "convert": "softmax" }],
    ["KLDivergence", {}, "KLDivergence", {}, [3, 2, 4], distributions, spread(2), { "convert": "softmax" }],
    ["BinaryFocalCrossEntropy", {}, "BinaryFocalCrossentropy", { "from_logits": true }, [4, 3], yesNo, spread(4)],
    [
        "BinaryFocalCrossEntropy", { "gamma": 1.5, "alpha": 0.4, "applyClassBalancing": true, "labelSmoothing": 0.1 },
        "BinaryFocalCrossentropy", { "gamma": 1.5, "alpha": 0.4, "apply_class_balancing": true, "label_smoothing": 0.1, "from_logits": true }, [3, 2, 4], yesNo, spread(4)
    ],
    ["SoftmaxFocalCrossEntropy", {}, "CategoricalFocalCrossentropy", { "from_logits": true }, [4, 5], oneHot, spread(3)],
    [
        "SoftmaxFocalCrossEntropy", { "gamma": 0.5, "alpha": 0.6, "labelSmoothing": 0.1 },
        "CategoricalFocalCrossentropy", { "gamma": 0.5, "alpha": 0.6, "label_smoothing": 0.1, "from_logits": true }, [3, 2, 4], distributions, spread(3)
    ],
    ["SparseSoftmaxFocalCrossEntropy", { "gamma": 3 }, "CategoricalFocalCrossentropy", { "gamma": 3, "from_logits": true }, [4, 5], classNumbers, spread(3), { "classes": "oneHot" }],
    ["Hinge", {}, "Hinge", {}, [4, 3], yesNo, spread(2)],
    ["Hinge", {}, "Hinge", {}, [3, 2, 4], signs, spread(2)],
    ["SquaredHinge", {}, "SquaredHinge", {}, [4, 3], signs, spread(2)],
    ["CategoricalHinge", {}, "CategoricalHinge", {}, [4, 5], oneHot, spread(2)],
    ["CategoricalHinge", {}, "CategoricalHinge", {}, [3, 2, 4], distributions, spread(2)],
    ["Dice", {}, "Dice", { "axis": [1] }, [4, 6], yesNo, probabilities],
    ["Dice", {}, "Dice", { "axis": [1, 2] }, [3, 4, 4], yesNo, probabilities],
    ["Tversky", {}, "Tversky", { "axis": [1] }, [4, 6], yesNo, probabilities],
    ["Tversky", { "alpha": 0.3, "beta": 0.7 }, "Tversky", { "alpha": 0.3, "beta": 0.7, "axis": [1, 2] }, [3, 4, 4], yesNo, probabilities]
].map(([ours, options, kind, kerasOptions, shape, drawTarget, drawOutput, { convert = null, classes = null } = {}]) => ({
    ours, options, kind, kerasOptions, shape, "yTrue": drawTarget(shape), "yPred": drawOutput(shape), convert, classes
}));

// GradWeaver's loss per sample, in float32 (its class numbers int32), in the interpreter.
async function oursOf({ ours, options, shape, yTrue, yPred, classes }) {
    const { graph, ops } = newGraph();
    const [targetShape, targetDType] = classes ? [shape.slice(0, -1), "int32"] : [shape, "float32"];
    const values = new gw.losses[ours](options).call(ops.input("yTrue", targetShape, targetDType), ops.input("yPred", shape, "float32"), ops);
    const [result] = await evaluate(graph, [values], { "feeds": { "yTrue": [yTrue, targetShape, targetDType], "yPred": [yPred, shape, "float32"] } });
    return result.values;
}

test("the losses compute what Keras's own do", { "skip": problem ?? false }, async () => {
    const results = inKeras(LOSSES.map(({ kind, kerasOptions, shape, yTrue, yPred, convert, classes }) => ({ kind, "options": kerasOptions, shape, yTrue, yPred, convert, classes })));
    for (const [index, loss] of LOSSES.entries()) {
        // Both in float32, Keras's in its own order of operations: within float32 precision.
        assertClose(await oursOf(loss), results[index], 1e-5);
    }
});
