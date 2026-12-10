// Weighted losses with `divideBy` "samples" against Keras's own, which divides by the number of
// samples: weights of samples as its `sample_weight`, and weights of classes as fit()'s
// `class_weight`, which Keras makes into weights of samples (it does not take both at once, so it
// is then given their product). One Python run computes every case.
// Skipped where no Python has Keras and TensorFlow, as on CI, which does not install them.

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
const COUNT = 12;
const CLASS_WEIGHTS = [1, 5, 0.25];

// A model of one Dense layer takes one step of SGD on the whole batch: the loss and the kernel.
const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
given = json.load(open(sys.argv[1]))
x = np.array(given["x"], dtype="float32").reshape(-1, 4)
numbers = np.array(given["numbers"], dtype="int32")
results = []
for case in given["cases"]:
    model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(3, use_bias=False)])
    model.set_weights([np.array(given["kernel"], dtype="float32").reshape(4, 3)])
    model.compile(optimizer=keras.optimizers.SGD(0.5), loss=getattr(keras.losses, case["loss"])(from_logits=True, **case["options"]))
    y = numbers if case["loss"].startswith("Sparse") else np.eye(3, dtype="float32")[numbers]
    more = {}
    if case["samples"]:
        more["sample_weight"] = np.array(given["samples"], dtype="float32")
        if case["classes"]:
            more["sample_weight"] *= np.array(given["classWeights"], dtype="float32")[numbers]
    else:
        more["class_weight"] = dict(enumerate(given["classWeights"]))
    history = model.fit(x, y, batch_size=len(x), epochs=1, shuffle=False, verbose=0, **more)
    results.append([history.history["loss"][0], *model.get_weights()[0].flatten().tolist()])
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

const random = new Random(19, "keras loss weights");
const normals = (count) => Array.from({ "length": count }, () => Math.fround(random.normal()));
const x = normals(COUNT * 4);
const kernel = normals(12);
const numbers = Array.from({ "length": COUNT }, () => random.below(3));
const samples = Array.from({ "length": COUNT }, (_, index) => [1, 0.5, 3, 0][index % 4]);

// [GradWeaver's loss and options, Keras's and options].
const LOSSES = [
    ["SparseSoftmaxCrossEntropy", {}, "SparseCategoricalCrossentropy", {}],
    ["SoftmaxCrossEntropy", {}, "CategoricalCrossentropy", {}],
    ["SoftmaxCrossEntropy", { "labelSmoothing": 0.2 }, "CategoricalCrossentropy", { "label_smoothing": 0.2 }],
    ["SoftmaxFocalCrossEntropy", {}, "CategoricalFocalCrossentropy", {}]
];
const CASES = LOSSES.flatMap(([ours, options, loss, kerasOptions]) => [[true, false], [false, true], [true, true]].map(([classes, weighted]) => ({ ours, "ourOptions": options, loss, "options": kerasOptions, classes, "samples": weighted })));

class Given extends gw.initializers.Initializer {
    initialize() {
        return kernel;
    }
}

async function stepOf({ ours, ourOptions, classes, "samples": weighted }) {
    const input = new gw.layers.Input({ "shape": [4] });
    const scores = new gw.layers.Dense({ "units": 3, "useBias": false, "kernelInitializer": new Given() }).connect(input);
    const loss = new gw.losses[ours]({ ...ourOptions, "divideBy": "samples", ...(classes ? { "classWeights": CLASS_WEIGHTS } : {}) });
    const model = await gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [loss], "sampleWeights": weighted, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.5 }) });
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(x.slice(index * 4, index * 4 + 4), [4]),
        "y": ours.startsWith("Sparse") ? new gw.data.Tensor([numbers[index]], [], { "dtype": "int32" }) : new gw.data.Tensor([0, 1, 2].map((each) => (each === numbers[index] ? 1 : 0)), [3]),
        ...(weighted ? { "weight": samples[index] } : {})
    }), { "batch": COUNT });
    dataset.add(...Array(COUNT).keys());
    const [log] = await model.fit(dataset, { "epochs": 1 });
    const identity = new gw.data.Tensor(Array.from({ "length": 16 }, (_, index) => (index % 5 === 0 ? 1 : 0)), [4, 4]);
    const [output] = await model.predict([identity]);
    const values = [log.losses.train[0], ...await output.data()];
    [identity, output].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return values;
}

test("weighted losses that divide by the samples, and their gradients, are Keras's", { "skip": problem ?? false }, async () => {
    const expected = inKeras({ x, kernel, numbers, samples, "classWeights": CLASS_WEIGHTS, "cases": CASES });
    for (const [index, each] of CASES.entries()) {
        try {
            assertClose(await stepOf(each), expected[index], 1e-5);
        } catch (error) {
            throw new Error(`${JSON.stringify(each)}, Keras's loss ${expected[index][0]}`, { "cause": error });
        }
    }
});
