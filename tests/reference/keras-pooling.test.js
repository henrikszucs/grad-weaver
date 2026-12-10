// The pooling layers against Keras's own: MaxPooling1D to 3D and AveragePooling1D to 3D with
// windows that overlap, leave gaps or a rest, and "same" padding (whose positions outside the
// input Keras never counts either), and the global ones with keepDims. One Python run computes
// every case, since TensorFlow takes a while to load. Skipped where no Python has Keras and
// TensorFlow, as on CI, which does not install them.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";
import { assertClose } from "../helpers/helpers.js";
import { layerOn } from "../helpers/layer-models.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
results = []
for case in json.load(open(sys.argv[1])):
    layer = getattr(keras.layers, case["kind"])(**case["options"])
    x = np.array(case["input"]["values"], dtype="float32").reshape(case["input"]["shape"])
    y = np.asarray(layer(x))
    results.append({"shape": list(y.shape), "values": y.flatten().tolist()})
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

const random = new Random(6, "keras-pooling");
const normals = (count) => Array.from({ "length": count }, () => random.normal());
const BATCH = 2;
// Keras's names of the options: poolSize as pool_size, keepDims as keepdims.
const kerasName = (name) => (name === "keepDims" ? "keepdims" : name.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`));
const kerasOptions = (options) => Object.fromEntries(Object.entries(options).map(([name, value]) => [kerasName(name), value]));

// A case: layer `kind` with `options` on samples of `shape`, ours run in the interpreter, and
// what Keras is given: the same options and input.
function caseOf(kind, options, shape) {
    const model = layerOn(new gw.layers[kind](options), [shape]);
    const input = { "shape": [BATCH, ...shape], "values": normals(BATCH * shape.reduce((a, b) => a * b)) };
    const ours = model.run([input.values], BATCH);
    model.release();
    return { "name": `${kind} ${JSON.stringify(options)}`, ours, "keras": { kind, "options": kerasOptions(options), input } };
}

const SEQUENCE = [7, 3];
const IMAGE = [6, 5, 3];
const VOLUME = [5, 4, 5, 2];

const CASES = [
    ["MaxPooling1D", { "poolSize": 3, "strides": 2, "padding": "same" }, SEQUENCE],
    ["MaxPooling1D", { "poolSize": 2 }, SEQUENCE],
    ["AveragePooling1D", { "poolSize": 3, "strides": 1, "padding": "same" }, SEQUENCE],
    ["AveragePooling1D", { "poolSize": 4, "strides": 3, "padding": "same" }, SEQUENCE],
    ["AveragePooling1D", { "poolSize": 2, "strides": 3 }, SEQUENCE],
    ["MaxPooling2D", { "poolSize": [3, 2], "strides": [2, 1], "padding": "same" }, IMAGE],
    ["MaxPooling2D", { "poolSize": 2, "strides": 3 }, IMAGE],
    ["AveragePooling2D", { "poolSize": 3, "strides": 2, "padding": "same" }, IMAGE],
    ["AveragePooling2D", { "poolSize": [2, 3] }, IMAGE],
    ["MaxPooling3D", { "poolSize": [2, 3, 2], "strides": [1, 2, 2], "padding": "same" }, VOLUME],
    ["MaxPooling3D", { "poolSize": 2 }, VOLUME],
    ["AveragePooling3D", { "poolSize": 3, "strides": 2, "padding": "same" }, VOLUME],
    ["AveragePooling3D", { "poolSize": [2, 2, 3], "strides": [3, 1, 1] }, VOLUME],
    ["GlobalMaxPooling1D", {}, SEQUENCE],
    ["GlobalAveragePooling1D", { "keepDims": true }, SEQUENCE],
    ["GlobalAveragePooling2D", { "keepDims": true }, IMAGE],
    ["GlobalMaxPooling3D", { "keepDims": true }, VOLUME],
    ["GlobalAveragePooling3D", {}, VOLUME]
];

test("the pooling layers compute what Keras's own do", { "skip": problem ?? false }, () => {
    const all = CASES.map(([kind, options, shape]) => caseOf(kind, options, shape));
    const theirs = inKeras(all.map((each) => each.keras));
    all.forEach(({ name, ours }, index) => {
        assert.deepEqual(ours.shape, theirs[index].shape, name);
        try {
            assertClose(ours.values, theirs[index].values, 1e-6);
        } catch (error) {
            error.message = `${name}: ${error.message}`;
            throw error;
        }
    });
});
