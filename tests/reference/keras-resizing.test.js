// The layers that scale and cut against Keras's and TensorFlow's own: Resize against Resizing with
// every interpolation, up and down, with and without antialiasing, and against UpSampling1D, 2D
// and 3D; SpaceToDepth and DepthToSpace against tf.nn.space_to_depth and depth_to_space; Cropping
// and ZeroPadding in 1-D to 3-D. One Python run computes every case, since TensorFlow takes a
// while to load. Skipped where no Python has Keras and TensorFlow, as on CI, which does not
// install them.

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

// A kind "nn.<name>" is TensorFlow's function of that name, given the options as arguments.
const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
import tensorflow as tf
results = []
for case in json.load(open(sys.argv[1])):
    x = np.array(case["input"]["values"], dtype="float32").reshape(case["input"]["shape"])
    if case["kind"].startswith("nn."):
        y = getattr(tf.nn, case["kind"][3:])(x, **case["options"]).numpy()
    else:
        y = np.asarray(getattr(keras.layers, case["kind"])(**case["options"])(x))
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

const random = new Random(7, "keras-resizing");
const normals = (count) => Array.from({ "length": count }, () => random.normal());
const BATCH = 2;

// A case: our layer `kind` with `options` on samples of `shape`, run in the interpreter, and
// what Keras is given (`theirs`: a kind of Keras or tf.nn, and its options), within `tolerance`.
function caseOf([kind, options], theirs, shape, tolerance = 1e-5) {
    const model = layerOn(new gw.layers[kind](options), [shape]);
    const input = { "shape": [BATCH, ...shape], "values": normals(BATCH * shape.reduce((a, b) => a * b)) };
    const ours = model.run([input.values], BATCH);
    model.release();
    return { "name": `${kind} ${JSON.stringify(options)}`, ours, tolerance, "keras": { "kind": theirs[0], "options": theirs[1], input } };
}

const SEQUENCE = [7, 3];
const IMAGE = [6, 5, 3];
const VOLUME = [3, 4, 5, 2];
// Our names of Keras's interpolations.
const METHODS = { "bilinear": "linear", "nearest": "nearest", "bicubic": "cubic", "lanczos3": "lanczos3", "lanczos5": "lanczos5", "area": "area" };

const CASES = [
    // Larger, smaller and both; TensorFlow's bicubic without antialiasing looks its weights up in
    // a table of 1024 positions, which is why it is further from the exact ones.
    ...Object.entries(METHODS).flatMap(([interpolation, method]) => [[9, 12], [3, 2], [4, 9]].flatMap(([height, width]) => [false, true].map((antialias) => caseOf(
        ["Resize", { "size": [height, width], method, antialias }],
        ["Resizing", { height, width, interpolation, antialias }],
        IMAGE,
        interpolation === "bicubic" && !antialias ? 2e-3 : 1e-5
    )))),
    caseOf(["Resize", { "scale": 3, "method": "nearest" }], ["UpSampling1D", { "size": 3 }], SEQUENCE),
    caseOf(["Resize", { "scale": [2, 3], "method": "nearest" }], ["UpSampling2D", { "size": [2, 3] }], IMAGE),
    caseOf(["Resize", { "scale": 2, "method": "linear" }], ["UpSampling2D", { "size": 2, "interpolation": "bilinear" }], IMAGE),
    caseOf(["Resize", { "scale": [2, 1, 2], "method": "nearest" }], ["UpSampling3D", { "size": [2, 1, 2] }], VOLUME),
    caseOf(["SpaceToDepth", { "blockSize": 2 }], ["nn.space_to_depth", { "block_size": 2 }], [4, 6, 3]),
    caseOf(["DepthToSpace", { "blockSize": 2 }], ["nn.depth_to_space", { "block_size": 2 }], [3, 2, 8]),
    caseOf(["Cropping1D", { "cropping": [2, 1] }], ["Cropping1D", { "cropping": [2, 1] }], SEQUENCE),
    caseOf(["Cropping2D", { "cropping": [[1, 2], [0, 1]] }], ["Cropping2D", { "cropping": [[1, 2], [0, 1]] }], IMAGE),
    caseOf(["Cropping2D", { "cropping": [1, 2] }], ["Cropping2D", { "cropping": [1, 2] }], IMAGE),
    caseOf(["Cropping3D", {}], ["Cropping3D", {}], VOLUME),
    caseOf(["ZeroPadding1D", { "padding": [0, 2] }], ["ZeroPadding1D", { "padding": [0, 2] }], SEQUENCE),
    caseOf(["ZeroPadding2D", { "padding": [[1, 0], [2, 3]] }], ["ZeroPadding2D", { "padding": [[1, 0], [2, 3]] }], IMAGE),
    caseOf(["ZeroPadding2D", {}], ["ZeroPadding2D", {}], IMAGE),
    caseOf(["ZeroPadding3D", { "padding": [1, 0, 2] }], ["ZeroPadding3D", { "padding": [1, 0, 2] }], VOLUME)
];

test("the layers that scale and cut compute what Keras's and TensorFlow's own do", { "skip": problem ?? false }, () => {
    const theirs = inKeras(CASES.map((each) => each.keras));
    CASES.forEach(({ name, ours, tolerance }, index) => {
        assert.deepEqual(ours.shape, theirs[index].shape, name);
        try {
            assertClose(ours.values, theirs[index].values, tolerance);
        } catch (error) {
            error.message = `${name}: ${error.message}`;
            throw error;
        }
    });
});
