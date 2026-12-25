// The optimizers of form "pytorch" against torch.optim's own classes: each one's weights through
// step() step after step from the same weights and gradients, with the learning rate set before
// each step as a scheduler sets it, to rates that change from step to step: SGD with momentum,
// dampening and Nesterov's, RMSprop centered and with momentum, Adagrad with lr_decay, Adadelta,
// Adam with AMSGrad, AdamW with the variables a group leaves undecayed, Adamax and NAdam, each
// with its weight decay, and each class with torch.optim's defaults alone (its learning rate
// too). One Python run computes every case. PyTorch is optional: where no Python has torch the
// test is skipped (under GRADWEAVER_STRICT it fails: strict.js).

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
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch"], "pytorch");
requireOnStrict("a Python with PyTorch is here", problem);

// A case's rates are null (the optimizer's own learning rate) or one per step, set into every
// group before its step. The variables that `exclude` names go into a group without decay.
const SCRIPT = `import json, sys
import torch
cases = json.load(open(sys.argv[1]))
results = []
for case in cases:
    variables = [torch.tensor(v["values"], dtype=torch.float32, requires_grad=True) for v in case["variables"]]
    excluded = [any(part in v["name"] for part in case.get("exclude") or []) for v in case["variables"]]
    groups = [{"params": [v for v, out in zip(variables, excluded) if not out]}]
    if any(excluded):
        groups.append({"params": [v for v, out in zip(variables, excluded) if out], "weight_decay": 0.0})
    optimizer = getattr(torch.optim, case["kind"])(groups, **case["options"])
    after = []
    for step, gradients in enumerate(case["steps"]):
        if case["rates"] is not None:
            for group in optimizer.param_groups:
                group["lr"] = case["rates"][step]
        for variable, gradient in zip(variables, gradients):
            variable.grad = torch.tensor(gradient, dtype=torch.float32)
        optimizer.step()
        after.append([v.detach().flatten().tolist() for v in variables])
    results.append(after)
print(json.dumps(results))
`;

function inPyTorch(cases) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-optim-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "cases.json")], { "encoding": "utf8", "timeout": 300000, "maxBuffer": 1 << 26 });
        if (run.status !== 0) {
            throw new Error(`PyTorch failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout.trim().split("\n").at(-1));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

const random = new Random(5, "pytorch-optimizers");
const valuesOf = (count) => Array.from({ "length": count }, () => (random.uniform() < 0.5 ? -1 : 1) * (0.2 + random.uniform()));
const VARIABLES = [{ "name": "dense/kernel", "shape": [6], "values": valuesOf(6) }, { "name": "dense/bias", "shape": [3], "values": valuesOf(3) }];
const GRADIENTS = Array.from({ "length": 8 }, () => VARIABLES.map(({ shape }) => valuesOf(shape[0])));

// A learning rate that changes from step to step, from 0 on the first (where a buffer without the
// learning rate still takes the gradient), as a scheduler's warmup and decay would.
const SHAPE = [0, 1, 0.5, 2, 0.1, 1.5, 0.7, 0.3];
const scheduled = (base) => (step) => base * SHAPE[step];

// The cases: our optimizer and its options (form "pytorch" added), torch.optim's class and its
// options, and the parts of variable names that a group of its own leaves undecayed.
const OPTIMIZERS = [
    ["SGD", {}, "SGD", {}],
    ["SGD", { "learningRate": scheduled(0.05), "momentum": 0.9 }, "SGD", { "momentum": 0.9 }],
    ["SGD", { "learningRate": scheduled(0.05), "momentum": 0.9, "dampening": 0.3, "weightDecay": 0.1, "excludeFromWeightDecay": ["bias"] }, "SGD", { "momentum": 0.9, "dampening": 0.3, "weight_decay": 0.1 }, ["bias"]],
    ["SGD", { "learningRate": scheduled(0.05), "momentum": 0.9, "nesterov": true, "weightDecay": 0.1 }, "SGD", { "momentum": 0.9, "nesterov": true, "weight_decay": 0.1 }],
    ["RMSprop", {}, "RMSprop", {}],
    ["RMSprop", { "learningRate": scheduled(0.01), "rho": 0.8, "momentum": 0.5, "centered": true, "weightDecay": 0.1 }, "RMSprop", { "alpha": 0.8, "momentum": 0.5, "centered": true, "weight_decay": 0.1 }],
    ["Adagrad", {}, "Adagrad", {}],
    ["Adagrad", { "learningRate": scheduled(0.1), "learningRateDecay": 0.2, "initialAccumulatorValue": 0.1, "weightDecay": 0.1 }, "Adagrad", { "lr_decay": 0.2, "initial_accumulator_value": 0.1, "weight_decay": 0.1 }],
    ["Adadelta", {}, "Adadelta", {}],
    ["Adadelta", { "learningRate": scheduled(0.5), "rho": 0.8, "epsilon": 1e-3, "weightDecay": 0.1 }, "Adadelta", { "rho": 0.8, "eps": 1e-3, "weight_decay": 0.1 }],
    ["Adam", {}, "Adam", {}],
    ["Adam", { "learningRate": scheduled(0.01), "beta2": 0.5, "amsgrad": true, "weightDecay": 0.1 }, "Adam", { "betas": [0.9, 0.5], "amsgrad": true, "weight_decay": 0.1 }],
    ["AdamW", {}, "AdamW", {}],
    ["AdamW", { "learningRate": scheduled(0.01), "weightDecay": 0.5, "excludeFromWeightDecay": ["bias"] }, "AdamW", { "weight_decay": 0.5 }, ["bias"]],
    ["Adamax", {}, "Adamax", {}],
    ["Adamax", { "learningRate": scheduled(0.01), "beta1": 0.8, "beta2": 0.5, "weightDecay": 0.1 }, "Adamax", { "betas": [0.8, 0.5], "weight_decay": 0.1 }],
    ["Nadam", {}, "NAdam", {}],
    ["Nadam", { "learningRate": scheduled(0.01), "beta1": 0.8, "beta2": 0.9, "momentumDecay": 0.1, "weightDecay": 0.1 }, "NAdam", { "betas": [0.8, 0.9], "momentum_decay": 0.1, "weight_decay": 0.1 }]
];

test("the optimizers of form \"pytorch\" step as torch.optim's own classes do", { "skip": problem ?? false }, async () => {
    const made = OPTIMIZERS.map(([kind, options]) => new gw.optimizers[kind]({ ...options, "form": "pytorch" }));
    const results = inPyTorch(OPTIMIZERS.map(([kind, options, torchKind, torchOptions, exclude], index) => ({
        "kind": torchKind,
        "options": torchOptions,
        exclude,
        // The rates of a learning rate that changes; torch.optim's own default where none is given.
        "rates": options.learningRate === undefined ? null : GRADIENTS.map((_, step) => made[index].learningRateAt(step)),
        "variables": VARIABLES.map(({ name, values }) => ({ name, values })),
        "steps": GRADIENTS
    })));
    for (const [index, [kind, options]] of OPTIMIZERS.entries()) {
        const optimizer = made[index];
        const steps = GRADIENTS.map((gradients, step) => ({ gradients, "learningRate": optimizer.learningRateAt(step) }));
        const after = await updatesOf(optimizer, VARIABLES, steps);
        after.forEach((values, step) => VARIABLES.forEach(({ name }, position) => {
            const expected = results[index][step][position];
            try {
                assertClose(values.get(name), expected, 2e-6);
            } catch (error) {
                error.message = `${kind} ${JSON.stringify(Object.keys(options))}, ${name} after step ${step}: ${error.message}`;
                throw error;
            }
        }));
    }
});
