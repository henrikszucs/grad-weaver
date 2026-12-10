// The optimizers and learning-rate schedules against Keras's own: each schedule's rates, and each
// optimizer's weights through apply_gradients() step after step from the same weights and
// gradients: SGD with momentum and Nesterov's, RMSprop centered and with momentum, Adagrad,
// Adadelta, Adamax, Nadam, Lion, and Adam with AMSGrad, weight decay and the variables it leaves
// out, clipping by value, and a schedule. One Python run computes every case, since Keras takes a
// while to load. Skipped where no Python has Keras and TensorFlow, as on CI, which does not
// install them.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";
import { assertClose } from "../helpers/helpers.js";
import { updatesOf } from "../helpers/optimizer-steps.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

// A learning rate is a number or { "kind", "options" }, a schedule of keras.optimizers.schedules.
// Whole numbers become floats, which JSON does not tell apart.
const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
cases = json.load(open(sys.argv[1]))
# Whole numbers from JSON as floats, which Keras would make int32 tensors (booleans and lists stay).
def floats(options):
    return {name: float(value) if type(value) is int else value for name, value in options.items()}
def schedule(case):
    return getattr(keras.optimizers.schedules, case["kind"])(**floats(case["options"]))
results = {"schedules": [], "optimizers": []}
for case in cases["schedules"]:
    made = schedule(case)
    results["schedules"].append([float(made(step)) for step in case["steps"]])
for case in cases["optimizers"]:
    options = dict(case["options"])
    if isinstance(options.get("learning_rate"), dict):
        options["learning_rate"] = schedule(options["learning_rate"])
    optimizer = getattr(keras.optimizers, case["kind"])(**options)
    variables = [keras.Variable(np.array(v["values"], dtype="float32"), name=v["name"]) for v in case["variables"]]
    if case.get("exclude"):
        optimizer.exclude_from_weight_decay(var_names=case["exclude"])
    after = []
    for gradients in case["steps"]:
        optimizer.apply_gradients([(np.array(g, dtype="float32"), v) for g, v in zip(gradients, variables)])
        after.append([np.asarray(v).flatten().tolist() for v in variables])
    results["optimizers"].append(after)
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

// Keras's names of our options: initialLearningRate is initial_learning_rate.
const snake = (options) => Object.fromEntries(Object.entries(options).map(([name, value]) => [name.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`), value]));

const STEPS = Array.from({ "length": 60 }, (_, step) => step);

// Each schedule, with periods whose ends fall between steps where Keras's float32 would have to
// decide a step on a boundary (CosineDecayRestarts), and on them where it need not.
const SCHEDULES = [
    ["ExponentialDecay", { "initialLearningRate": 0.1, "decaySteps": 7, "decayRate": 0.6 }],
    ["ExponentialDecay", { "initialLearningRate": 0.1, "decaySteps": 7, "decayRate": 0.6, "staircase": true }],
    ["InverseTimeDecay", { "initialLearningRate": 0.1, "decaySteps": 7, "decayRate": 0.6, "staircase": true }],
    ["PiecewiseConstantDecay", { "boundaries": [10, 25, 40], "values": [0.1, 0.05, 0.01, 0.001] }],
    ["PolynomialDecay", { "initialLearningRate": 0.1, "decaySteps": 20, "endLearningRate": 0.001, "power": 0.5 }],
    ["PolynomialDecay", { "initialLearningRate": 0.1, "decaySteps": 20, "power": 2, "cycle": true }],
    ["CosineDecay", { "initialLearningRate": 0.1, "decaySteps": 40, "alpha": 0.05 }],
    ["CosineDecay", { "initialLearningRate": 0.01, "decaySteps": 40, "alpha": 0.05, "warmupTarget": 0.1, "warmupSteps": 10 }],
    ["CosineDecayRestarts", { "initialLearningRate": 0.1, "firstDecaySteps": 6.5, "tMul": 2, "mMul": 0.7, "alpha": 0.1 }],
    ["CosineDecayRestarts", { "initialLearningRate": 0.1, "firstDecaySteps": 6.5, "tMul": 1, "mMul": 0.9 }]
];

const random = new Random(5, "keras-optimizers");
// Gradients of about 1 and none near 0, where Keras's Adam and ours differ by how they scale ε.
const gradientsOf = (count) => Array.from({ "length": count }, () => (random.uniform() < 0.5 ? -1 : 1) * (0.2 + random.uniform()));
const VARIABLES = [{ "name": "dense/kernel", "keras": "kernel", "shape": [6], "values": gradientsOf(6) }, { "name": "dense/bias", "keras": "bias", "shape": [3], "values": gradientsOf(3) }];
const GRADIENTS = Array.from({ "length": 8 }, () => VARIABLES.map(({ shape }) => gradientsOf(shape[0])));

// The cases: our optimizer and its options, Keras's optimizer and options, and the parts of
// variable names it does not decay.
const cosine = { "initialLearningRate": 0, "decaySteps": 6, "warmupTarget": 0.05, "warmupSteps": 2 };
const OPTIMIZERS = [
    ["SGD", { "learningRate": 0.05 }, "SGD", { "learning_rate": 0.05 }],
    ["SGD", { "learningRate": 0.05, "momentum": 0.9 }, "SGD", { "learning_rate": 0.05, "momentum": 0.9 }],
    ["SGD", { "learningRate": 0.05, "momentum": 0.9, "nesterov": true, "weightDecay": 0.1, "excludeFromWeightDecay": ["bias"] }, "SGD", { "learning_rate": 0.05, "momentum": 0.9, "nesterov": true, "weight_decay": 0.1 }, ["bias"]],
    ["RMSprop", { "learningRate": 0.01 }, "RMSprop", { "learning_rate": 0.01 }],
    ["RMSprop", { "learningRate": 0.01, "rho": 0.8, "momentum": 0.5, "centered": true }, "RMSprop", { "learning_rate": 0.01, "rho": 0.8, "momentum": 0.5, "centered": true }],
    ["Adagrad", { "learningRate": 0.1 }, "Adagrad", { "learning_rate": 0.1 }],
    ["Adadelta", { "learningRate": 0.5 }, "Adadelta", { "learning_rate": 0.5 }],
    ["Adadelta", { "learningRate": 0.5, "rho": 0.8, "epsilon": 1e-3 }, "Adadelta", { "learning_rate": 0.5, "rho": 0.8, "epsilon": 1e-3 }],
    ["Adamax", { "learningRate": 0.01 }, "Adamax", { "learning_rate": 0.01 }],
    ["Adamax", { "learningRate": 0.01, "beta1": 0.8, "beta2": 0.5 }, "Adamax", { "learning_rate": 0.01, "beta_1": 0.8, "beta_2": 0.5 }],
    ["Nadam", { "learningRate": 0.01 }, "Nadam", { "learning_rate": 0.01 }],
    ["Nadam", { "learningRate": 0.01, "beta1": 0.8, "beta2": 0.9, "weightDecay": 0.1 }, "Nadam", { "learning_rate": 0.01, "beta_1": 0.8, "beta_2": 0.9, "weight_decay": 0.1 }],
    ["Lion", { "learningRate": 0.01 }, "Lion", { "learning_rate": 0.01 }],
    ["Lion", { "learningRate": 0.01, "beta1": 0.5, "beta2": 0.8, "clipValue": 0.5 }, "Lion", { "learning_rate": 0.01, "beta_1": 0.5, "beta_2": 0.8, "clipvalue": 0.5 }],
    ["Adam", { "learningRate": 0.01 }, "Adam", { "learning_rate": 0.01 }],
    ["Adam", { "learningRate": 0.01, "beta2": 0.5, "amsgrad": true }, "Adam", { "learning_rate": 0.01, "beta_2": 0.5, "amsgrad": true }],
    ["Adam", { "learningRate": 0.01, "weightDecay": 0.5, "excludeFromWeightDecay": ["bias"] }, "AdamW", { "learning_rate": 0.01, "weight_decay": 0.5 }, ["bias"]],
    ["Adam", { "learningRate": 0.01, "clipValue": 0.5 }, "Adam", { "learning_rate": 0.01, "clipvalue": 0.5 }],
    ["Adam", { "learningRate": new gw.optimizers.schedules.CosineDecay(cosine) }, "Adam", { "learning_rate": { "kind": "CosineDecay", "options": snake(cosine) } }]
];

test("the schedules and the optimizers compute what Keras's own do", { "skip": problem ?? false }, async () => {
    const results = inKeras({
        "schedules": SCHEDULES.map(([kind, options]) => ({ kind, "options": snake(options), "steps": STEPS })),
        "optimizers": OPTIMIZERS.map(([, , kind, options, exclude]) => ({
            kind,
            options,
            exclude,
            "variables": VARIABLES.map(({ keras, values }) => ({ "name": keras, values })),
            "steps": GRADIENTS
        }))
    });
    SCHEDULES.forEach(([kind, options], index) => {
        const schedule = new gw.optimizers.schedules[kind](options);
        assertClose(STEPS.map((step) => schedule.rateAt(step)), results.schedules[index], 1e-6);
    });
    for (const [index, [kind, options]] of OPTIMIZERS.entries()) {
        const optimizer = new gw.optimizers[kind](options);
        const steps = GRADIENTS.map((gradients, step) => ({ gradients, "learningRate": optimizer.learningRateAt(step) }));
        const after = await updatesOf(optimizer, VARIABLES, steps);
        // Keras's Adam adds ε to the square root before its bias correction, which makes it
        // larger by up to 1 / √(1 − β₂): with gradients of about 1, far less than float32
        // precision. The other rules are Keras's, operation for operation.
        const tolerance = kind === "Adam" ? 1e-5 : 2e-6;
        after.forEach((values, step) => VARIABLES.forEach(({ name }, position) => {
            assertClose(values.get(name), results.optimizers[index][step][position], tolerance);
        }));
    }
});
