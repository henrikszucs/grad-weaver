// Weighted losses against PyTorch's own, as the default `divideBy` "weights" promises: the losses,
// and the gradients, from one step of SGD on a Dense layer. nn.CrossEntropyLoss with `weight` (and
// `ignore_index`) divides by the sum of the weights; BCEWithLogitsLoss with `pos_weight` divides by
// the number of values, which is `divideBy` "samples" here; samples' weights are a weighted mean of
// the losses of samples. Skipped where no Python has torch (a failure under GRADWEAVER_STRICT, as on
// CI: strict.js).

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { Given, numbers } from "../helpers/recurrent-reference.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch"], "pytorch");
requireOnStrict("a Python with PyTorch is here", problem);

const SCRIPT = `import json, sys
import torch
results = []
for case in json.load(open(sys.argv[1])):
    x = torch.tensor(case["x"], dtype=torch.float64).reshape(case["xShape"])
    kernel = torch.tensor(case["kernel"], dtype=torch.float64).reshape(case["xShape"][-1], 3).requires_grad_()
    scores = x @ kernel
    weights = torch.tensor(case["classWeights"], dtype=torch.float64) if case["classWeights"] else None
    if case["kind"] == "binary":
        y = torch.tensor(case["y"], dtype=torch.float64).reshape(scores.shape)
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(case["positiveWeight"], dtype=torch.float64))(scores, y)
    else:
        y = torch.tensor(case["y"]).reshape(scores.shape[:-1])
        flat = scores.reshape(-1, 3)
        if case["samples"]:
            each = torch.nn.CrossEntropyLoss(reduction="none")(flat, y.reshape(-1)).reshape(y.shape)
            w = torch.tensor(case["samples"], dtype=torch.float64).reshape([-1] + [1] * (y.dim() - 1)).expand(y.shape)
            if weights is not None:
                w = w * weights[y]
            loss = (w * each).sum() / w.sum()
        else:
            loss = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=case["ignore"])(flat, y.reshape(-1))
    loss.backward()
    results.append({"loss": loss.item(), "kernel": (kernel - 0.5 * kernel.grad).flatten().tolist()})
print(json.dumps(results))
`;

function inPyTorch(cases) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-weights-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "cases.json")], { "encoding": "utf8", "timeout": 120000 });
        if (run.status !== 0) {
            throw new Error(`PyTorch failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout);
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

const COUNT = 10;
const CLASS_WEIGHTS = [1, 5, 0.25];
const SAMPLES = [1, 0.5, 3, 0, 2, 1, 1, 4, 0.1, 1];
// Cases of outputs [batch, 3] and [batch, 4, 3].
const CASES = [[], [4]].flatMap((positions, shape) => {
    const values = COUNT * (positions[0] ?? 1);
    const common = { "xShape": [COUNT, ...positions, 5], "x": numbers(values * 5, 31 + shape), "kernel": numbers(15, 41), "ignore": -100, "classWeights": null, "samples": null };
    const classes = { ...common, "kind": "classes", "y": numbers(values, 51 + shape).map((value) => Math.floor(Math.abs(value) * 1e4) % 3) };
    return [
        { ...classes, "classWeights": CLASS_WEIGHTS },
        { ...classes, "classWeights": CLASS_WEIGHTS, "ignore": 0 },
        { ...classes, "samples": SAMPLES },
        { ...classes, "classWeights": CLASS_WEIGHTS, "samples": SAMPLES },
        { ...common, "kind": "binary", "positiveWeight": 4, "y": numbers(values * 3, 61 + shape).map((value) => (value > 0.3 ? 1 : 0)) }
    ];
});

const oneHot = (y) => y.flatMap((number) => [0, 1, 2].map((each) => (each === number ? 1 : 0)));

// The loss of one step on the whole batch, and the kernel after it, with class numbers or one-hot.
async function stepOf({ kind, xShape: [, ...shape], x, kernel, y, ignore, classWeights, samples, positiveWeight }, dense) {
    const input = new gw.layers.Input({ shape });
    const scores = new gw.layers.Dense({ "units": 3, "useBias": false, "kernelInitializer": new Given(kernel) }).connect(input);
    const options = { ...(classWeights ? { classWeights } : {}) };
    const loss = {
        "binary": () => new gw.losses.BinaryCrossEntropy({ positiveWeight, "divideBy": "samples" }),
        "classes": () => (dense ? new gw.losses.SoftmaxCrossEntropy(options) : new gw.losses.SparseSoftmaxCrossEntropy({ ...options, ...(ignore >= 0 ? { "ignoreClass": ignore } : {}) }))
    }[kind]();
    const model = await gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [loss], "sampleWeights": samples !== null, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.5 }) });
    const numbersOnly = kind === "classes" && !dense;
    const targets = kind === "classes" && dense ? oneHot(y) : y;
    const part = (values, index) => values.slice(index * values.length / COUNT, (index + 1) * values.length / COUNT);
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(part(x, index), shape),
        "y": new gw.data.Tensor(part(targets, index), [...shape.slice(0, -1), ...(numbersOnly ? [] : [3])], { "dtype": numbersOnly ? "int32" : "float32" }),
        ...(samples ? { "weight": samples[index] } : {})
    }), { "batch": COUNT });
    dataset.add(...Array(COUNT).keys());
    const [log] = await model.fit(dataset, { "epochs": 1 });
    // The kernel: what the rows of the identity matrix are multiplied to.
    const rows = shape.length === 1 ? 5 : 8;
    const probe = new gw.data.Tensor(Array.from({ "length": rows * 5 * (shape.length === 1 ? 1 : 4) }, (_, index) => (index % 6 === 0 && index < 25 ? 1 : 0)), [rows, ...shape]);
    const [output] = await model.predict([probe]);
    const after = [...await output.data()].slice(0, 15);
    [probe, output].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return [log.losses.train[0], ...after];
}

test("weighted losses and their gradients are PyTorch's", { "skip": problem ?? false }, async () => {
    const results = inPyTorch(CASES);
    for (const [index, each] of CASES.entries()) {
        const expected = [results[index].loss, ...results[index].kernel];
        assertClose(await stepOf(each, false), expected, 1e-5);
        if (each.kind === "classes" && each.ignore < 0) {
            assertClose(await stepOf(each, true), expected, 1e-5);
        }
    }
});
