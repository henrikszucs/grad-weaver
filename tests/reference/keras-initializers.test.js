// The initializers against Keras's own: the fans of each kind of kernel (Keras's compute_fans),
// exactly; the spread of each random initializer over a large kernel, which Keras draws from
// other random numbers, so its mean, deviation and largest value are compared, not its values;
// and Constant and Identity, value for value. HeNormal is not truncated, unlike Keras's (the
// plan's decision 6): only its deviation is compared. One Python run computes every case, since
// Keras takes a while to load. Skipped where no Python has Keras and TensorFlow, as on CI, which
// does not install them.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";
import { fansOf } from "../../src/initializers/scaling.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

// The request: { fans: [shape], draws: [{ kind, options, shape, center }], fixed: [{ kind,
// options, shape }] }, options in Keras's names.
const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
from keras.src.initializers.random_initializers import compute_fans
request = json.load(open(sys.argv[1]))
fans = [list(compute_fans(tuple(shape))) for shape in request["fans"]]
draws = []
for case in request["draws"]:
    values = np.asarray(getattr(keras.initializers, case["kind"])(seed=1, **case["options"])(tuple(case["shape"])), dtype="float64")
    draws.append({"mean": float(values.mean()), "deviation": float(values.std()), "largest": float(np.abs(values - case["center"]).max())})
fixed = [np.asarray(getattr(keras.initializers, case["kind"])(**case["options"])(tuple(case["shape"])), dtype="float64").ravel().tolist() for case in request["fixed"]]
print(json.dumps({"fans": fans, "draws": draws, "fixed": fixed}))
`;

function inKeras(request) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-"));
    try {
        writeFileSync(join(folder, "request.json"), JSON.stringify(request));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "request.json")], { "encoding": "utf8", "timeout": 300000, "maxBuffer": 1 << 26 });
        if (run.status !== 0) {
            throw new Error(`Keras failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout.trim().split("\n").at(-1));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

// GradWeaver's options in Keras's names: camelCase values in snake case, RandomUniform's range.
const snake = (text) => text.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`);
function kerasOptions(options) {
    return Object.fromEntries(Object.entries(options).map(([name, value]) => {
        const renamed = { "min": "minval", "max": "maxval" }[name] ?? name;
        return [renamed, typeof value === "string" ? snake(value) : value];
    }));
}

const KERNELS = [[], [10], [30, 20], [5, 4, 8], [3, 3, 4, 8], [2, 3, 3, 4, 8], [3, 3, 16, 1]];

// Random initializers over a large kernel: [kind, options, mean, bounded] (bounded: its values
// stop at a limit, which Keras's and GradWeaver's largest values both reach about).
const SHAPE = [3, 3, 32, 64];
const DRAWS = [
    ["RandomNormal", { "mean": 1, "stddev": 0.5 }, 1, false],
    ["TruncatedNormal", { "mean": -1, "stddev": 2 }, -1, true],
    ["RandomUniform", { "min": -0.5, "max": 1.5 }, 0.5, true],
    ...["fanIn", "fanOut", "fanAvg"].flatMap((mode) => ["truncatedNormal", "untruncatedNormal", "uniform"].map((distribution) =>
        ["VarianceScaling", { "scale": 1.5, mode, distribution }, 0, distribution !== "untruncatedNormal"])),
    ["GlorotUniform", {}, 0, true], ["GlorotNormal", {}, 0, true], ["HeNormal", {}, 0, false], ["HeUniform", {}, 0, true],
    ["LecunNormal", {}, 0, true], ["LecunUniform", {}, 0, true]
];

const FIXED = [["Constant", { "value": -2.5 }, [3, 4]], ["Identity", {}, [4, 4]], ["Identity", { "gain": 2 }, [3, 5]], ["Identity", {}, [5, 2]]];

test("the initializers start as Keras's do", { "skip": problem ?? false }, () => {
    const keras = inKeras({
        "fans": KERNELS,
        "draws": DRAWS.map(([kind, options, center]) => ({ kind, "options": kerasOptions(options), "shape": SHAPE, center })),
        "fixed": FIXED.map(([kind, options, shape]) => ({ kind, "options": kerasOptions(options), shape }))
    });
    KERNELS.forEach((shape, index) => {
        const { fanIn, fanOut } = fansOf(shape);
        assert.deepEqual([fanIn, fanOut], keras.fans[index], `the fans of [${shape}]`);
    });
    DRAWS.forEach(([kind, options, center, bounded], index) => {
        const values = Array.from(new gw.initializers[kind](options).initialize(SHAPE, new Random(1, "keras")));
        const mean = values.reduce((a, b) => a + b, 0) / values.length;
        const deviation = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length);
        const largest = Math.max(...values.map((value) => Math.abs(value - center)));
        const theirs = keras.draws[index];
        const name = `${kind} ${JSON.stringify(options)}`;
        assert.ok(Math.abs(mean - theirs.mean) < theirs.deviation * 0.04, `${name}: mean ${mean}, Keras's ${theirs.mean}`);
        assert.ok(Math.abs(deviation / theirs.deviation - 1) < 0.03, `${name}: deviation ${deviation}, Keras's ${theirs.deviation}`);
        if (bounded) {
            assert.ok(Math.abs(largest / theirs.largest - 1) < 0.02, `${name}: largest ${largest} from ${center}, Keras's ${theirs.largest}`);
        }
    });
    FIXED.forEach(([kind, options, shape], index) => {
        assert.deepEqual(Array.from(new gw.initializers[kind](options).initialize(shape)), keras.fixed[index], `${kind} ${JSON.stringify(options)} [${shape}]`);
    });
});
