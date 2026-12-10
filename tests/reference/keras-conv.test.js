// The convolution layers against Keras's own, given the same weights: Conv1D (with "causal"
// padding), Conv2D and Conv3D, their transposes (whose result sizes and padding Keras works out
// from the padding, the strides, the dilation and the output padding), and the depthwise and
// separable ones (whose kernels hold Keras's in the same order). One Python run computes every
// case, since TensorFlow takes a while to load. Skipped where no Python has Keras and TensorFlow,
// as on CI, which does not install them. Keras runs on the CPU, since TensorFlow's convolutions on
// a GPU may round their products to TF32. Keras refuses strides above 1 with dilations above 1 in
// transposes, and TensorFlow in depthwise convolutions, so no case has both.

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
# On the CPU: a GPU's convolutions may round their products to TF32.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
results = []
for case in json.load(open(sys.argv[1])):
    layer = getattr(keras.layers, case["kind"])(**case["options"])
    x = np.array(case["input"]["values"], dtype="float32").reshape(case["input"]["shape"])
    layer(x)
    for name, values in case["weights"].items():
        variable = getattr(layer, name)
        variable.assign(np.array(values, dtype="float32").reshape(variable.shape))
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

const random = new Random(5, "keras-conv");
const normals = (count) => Array.from({ "length": count }, () => random.normal());
const BATCH = 2;
const snake = (name) => name.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`);
// Keras's names of the options: kernelSize as kernel_size, and so on.
const kerasOptions = (options) => Object.fromEntries(Object.entries(options).map(([name, value]) => [snake(name), value]));

/**
 * A case: layer `kind` with `options` on samples of `shape`, ours run in the interpreter with
 * random weights, and what Keras is given: the same options, input and weights.
 */
function caseOf(kind, options, shape) {
    const layer = new gw.layers[kind](options);
    const model = layerOn(layer, [shape]);
    const weights = {};
    for (const [name, { values }] of Object.entries(model.variables())) {
        const short = name.slice(layer.name.length + 1);
        const given = normals(values.length);
        model.setWeight(short, given);
        weights[snake(short)] = given;
    }
    const input = { "shape": [BATCH, ...shape], "values": normals(BATCH * shape.reduce((a, b) => a * b)) };
    const ours = model.run([input.values], BATCH);
    model.release();
    return { "name": `${kind} ${JSON.stringify(options)}`, ours, "keras": { kind, "options": kerasOptions(options), input, weights } };
}

const SEQUENCE = [7, 6];
const SHORT = [4, 6];
const IMAGE = [6, 5, 6];
const SMALL = [4, 3, 6];
const VOLUME = [5, 4, 5, 4];
const CLIP = [3, 3, 2, 4];

const CASES = [
    ["Conv1D", { "filters": 4, "kernelSize": 3, "padding": "causal", "dilationRate": 2 }, SEQUENCE],
    ["Conv1D", { "filters": 3, "kernelSize": 3, "padding": "causal", "strides": 2 }, SEQUENCE],
    ["Conv1D", { "filters": 6, "kernelSize": 3, "strides": 2, "padding": "same", "groups": 3, "activation": "relu" }, SEQUENCE],
    ["Conv1D", { "filters": 2, "kernelSize": 2, "useBias": false }, SEQUENCE],
    ["Conv2D", { "filters": 4, "kernelSize": [3, 2], "padding": "same", "dilationRate": [2, 1], "groups": 2 }, IMAGE],
    ["Conv3D", { "filters": 3, "kernelSize": 3 }, VOLUME],
    ["Conv3D", { "filters": 4, "kernelSize": [3, 2, 3], "strides": [2, 1, 2], "padding": "same", "activation": "relu" }, VOLUME],
    ["Conv3D", { "filters": 4, "kernelSize": [2, 3, 2], "padding": "same", "dilationRate": [2, 1, 2], "groups": 2 }, VOLUME],
    ["Conv3D", { "filters": 2, "kernelSize": [3, 1, 1], "strides": 3, "useBias": false }, VOLUME],
    ["Conv1DTranspose", { "filters": 3, "kernelSize": 3, "strides": 2, "padding": "same" }, SHORT],
    ["Conv1DTranspose", { "filters": 3, "kernelSize": 4, "strides": 2, "padding": "same" }, SHORT],
    ["Conv1DTranspose", { "filters": 3, "kernelSize": 3, "strides": 2, "padding": "valid" }, SHORT],
    ["Conv1DTranspose", { "filters": 2, "kernelSize": 2, "strides": 3, "padding": "valid" }, SHORT],
    ["Conv1DTranspose", { "filters": 2, "kernelSize": 3, "strides": 3, "padding": "same", "outputPadding": 2 }, SHORT],
    ["Conv1DTranspose", { "filters": 2, "kernelSize": 4, "strides": 2, "padding": "same", "outputPadding": 1 }, SHORT],
    ["Conv1DTranspose", { "filters": 2, "kernelSize": 5, "strides": 2, "padding": "valid", "outputPadding": 1, "activation": "relu" }, SHORT],
    ["Conv1DTranspose", { "filters": 2, "kernelSize": 3, "padding": "same", "dilationRate": 2 }, SHORT],
    ["Conv2DTranspose", { "filters": 3, "kernelSize": [3, 4], "strides": 2, "padding": "same" }, SMALL],
    ["Conv2DTranspose", { "filters": 2, "kernelSize": 3, "strides": [2, 1], "padding": "valid", "outputPadding": [1, 0] }, SMALL],
    ["Conv2DTranspose", { "filters": 2, "kernelSize": [2, 3], "strides": [3, 2], "padding": "same", "outputPadding": [2, 1], "useBias": false }, SMALL],
    ["Conv2DTranspose", { "filters": 2, "kernelSize": 3, "padding": "same", "dilationRate": [2, 1] }, SMALL],
    ["Conv3DTranspose", { "filters": 3, "kernelSize": [3, 2, 3], "strides": 2, "padding": "same" }, CLIP],
    ["Conv3DTranspose", { "filters": 2, "kernelSize": 3, "strides": [3, 2, 1], "padding": "valid", "outputPadding": [2, 1, 0] }, CLIP],
    ["Conv3DTranspose", { "filters": 2, "kernelSize": [2, 2, 3], "strides": [2, 3, 2], "padding": "same", "outputPadding": [1, 2, 0], "activation": "relu" }, CLIP],
    ["Conv3DTranspose", { "filters": 2, "kernelSize": 2, "padding": "same", "dilationRate": [2, 1, 1], "useBias": false }, CLIP],
    ["DepthwiseConv1D", { "kernelSize": 3, "padding": "same", "depthMultiplier": 2 }, SEQUENCE],
    ["DepthwiseConv1D", { "kernelSize": 2, "strides": 2 }, SEQUENCE],
    ["DepthwiseConv2D", { "kernelSize": 3, "padding": "same" }, IMAGE],
    ["DepthwiseConv2D", { "kernelSize": [3, 2], "strides": 2, "depthMultiplier": 3, "activation": "relu" }, IMAGE],
    ["DepthwiseConv2D", { "kernelSize": 2, "padding": "same", "dilationRate": 2, "useBias": false }, IMAGE],
    ["SeparableConv1D", { "filters": 5, "kernelSize": 3, "padding": "same", "depthMultiplier": 2 }, SEQUENCE],
    ["SeparableConv1D", { "filters": 3, "kernelSize": 2, "strides": 2, "activation": "relu" }, SEQUENCE],
    ["SeparableConv2D", { "filters": 4, "kernelSize": 3, "padding": "same" }, IMAGE],
    ["SeparableConv2D", { "filters": 3, "kernelSize": [2, 3], "strides": 2, "depthMultiplier": 2 }, IMAGE],
    ["SeparableConv2D", { "filters": 2, "kernelSize": 2, "padding": "same", "dilationRate": [1, 2], "useBias": false }, IMAGE]
];

test("the convolution layers compute what Keras's own do, given the same weights", { "skip": problem ?? false }, () => {
    const all = CASES.map(([kind, options, shape]) => caseOf(kind, options, shape));
    const theirs = inKeras(all.map((each) => each.keras));
    all.forEach(({ name, ours }, index) => {
        assert.deepEqual(ours.shape, theirs[index].shape, name);
        try {
            assertClose(ours.values, theirs[index].values, 1e-4);
        } catch (error) {
            error.message = `${name}: ${error.message}`;
            throw error;
        }
    });
});
