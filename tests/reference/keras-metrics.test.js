// The metrics of classes against Keras's own: the same outputs and targets, two batches of them,
// through Keras's metric classes and through evaluate(). Where Keras has a metric only in another
// form, the case says how it is asked: the precision and recall of one class out of several are
// Keras's with top_k=1 and class_id, and yes-or-no scores are given to it as probabilities. One
// Python run computes every case, since Keras takes a while to load. Skipped where no Python has
// Keras and TensorFlow, as on CI, which does not install them.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

// A case: { kind, options, data }: Keras's metric class, its options, and the name of its data:
// { yTrue, yPred, shape, sparse, convert }, flat values of two batches.
const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
given = json.load(open(sys.argv[1]))
results = []
for case in given["cases"]:
    data = given["data"][case["data"]]
    shape = data["shape"]
    y_pred = np.array(data["yPred"], dtype="float32").reshape(shape)
    y_true = np.array(data["yTrue"], dtype="int32" if data["sparse"] else "float32").reshape(shape[:-1] if data["sparse"] else shape)
    if data["convert"] == "sigmoid":
        y_pred = 1 / (1 + np.exp(-y_pred))
    metric = getattr(keras.metrics, case["kind"])(**case["options"])
    half = shape[0] // 2
    metric.update_state(y_true[:half], y_pred[:half])
    metric.update_state(y_true[half:], y_pred[half:])
    results.append(float(np.asarray(metric.result()).reshape(-1)[0]))
print(json.dumps(results))
`;

function inKeras(given) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(given));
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

const random = new Random(17, "keras-metrics");
const COUNT = 120;
const CLASSES = 6;
const numbers = Array.from({ "length": COUNT }, () => random.below(CLASSES));
const scores = numbers.flatMap((target) => Array.from({ "length": CLASSES }, (_, index) => Math.fround(random.normal() + (index === target ? 1.2 : 0))));
const answers = Array.from({ "length": COUNT * 2 }, () => (random.uniform() < 0.25 ? 1 : 0));
const DATA = {
    "sparse": { "yTrue": numbers, "yPred": scores, "shape": [COUNT, CLASSES], "sparse": true, "convert": null },
    "categorical": { "yTrue": numbers.flatMap((target) => Array.from({ "length": CLASSES }, (_, index) => (index === target ? 1 : 0))), "yPred": scores, "shape": [COUNT, CLASSES], "sparse": false, "convert": null },
    "binary": { "yTrue": answers, "yPred": answers.map((yes) => Math.fround(random.normal() + 1.5 * yes - 0.5)), "shape": [COUNT, 2], "sparse": false, "convert": "sigmoid" }
};

// [the data, GradWeaver's metric and options, Keras's and options].
const CASES = [
    ["binary", "Precision", {}, "Precision", { "thresholds": 0.5 }],
    ["binary", "Recall", {}, "Recall", { "thresholds": 0.5 }],
    ["binary", "AUC", {}, "AUC", {}],
    ["binary", "AUC", { "thresholds": 50 }, "AUC", { "num_thresholds": 50 }],
    ["binary", "AUC", { "curve": "pr" }, "AUC", { "curve": "PR" }],
    ...[0, 3].flatMap((classId) => ["Precision", "Recall"].map((name) => ["categorical", name, { "kind": "categorical", classId }, name, { "top_k": 1, "class_id": classId }])),
    ...["macro", "micro", "weighted"].map((average) => ["categorical", "F1", { "kind": "categorical", average }, "F1Score", { average }]),
    ["categorical", "TopKCategoricalAccuracy", { "k": 2 }, "TopKCategoricalAccuracy", { "k": 2 }],
    ["categorical", "MeanIoU", { "kind": "categorical" }, "MeanIoU", { "num_classes": CLASSES, "sparse_y_true": false, "sparse_y_pred": false }],
    ["sparse", "SparseTopKCategoricalAccuracy", { "k": 3 }, "SparseTopKCategoricalAccuracy", { "k": 3 }],
    ["sparse", "MeanIoU", { "kind": "sparse" }, "MeanIoU", { "num_classes": CLASSES, "sparse_y_pred": false }]
];

// What evaluate() gives for a metric, of a model whose output is its input.
async function oursOf(name, metric) {
    const { yTrue, yPred, shape: [count, width], sparse } = DATA[name];
    const input = new gw.layers.Input({ "shape": [width] });
    const loss = { "sparse": gw.losses.SparseSoftmaxCrossEntropy, "categorical": gw.losses.SoftmaxCrossEntropy, "binary": gw.losses.BinaryCrossEntropy }[name];
    const model = await gw.model.create({ "inputs": [input], "outputs": [input], "losses": [new loss()], "metrics": [metric], "optimizer": new gw.optimizers.Adam() });
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(yPred.slice(index * width, (index + 1) * width), [width]),
        "y": sparse ? new gw.data.Tensor([yTrue[index]], [], { "dtype": "int32" }) : new gw.data.Tensor(yTrue.slice(index * width, (index + 1) * width), [width])
    }), { "batch": count / 2 });
    dataset.add(...Array.from({ "length": count }, (_, index) => index));
    const { metrics } = await model.evaluate(dataset);
    await model.dispose();
    return metrics[0];
}

test("the metrics of classes compute what Keras's own do", { "skip": problem ?? false }, async () => {
    const results = inKeras({ "data": DATA, "cases": CASES.map(([data, , , kind, options]) => ({ data, kind, options })) });
    const ours = [];
    for (const [data, name, options] of CASES) {
        ours.push(await oursOf(data, new gw.metrics[name](options)));
    }
    // Keras calculates from its counts in float32.
    assertClose(ours, results, 1e-5);
});
