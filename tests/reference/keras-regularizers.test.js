// Regularizers against Keras's own: Dense, Conv2D, Embedding and LSTM layers with L1, L2 and L1L2 of
// their weights take one step of SGD on the whole batch, from the same weights. The weights after
// the step agree, and so does the loss once Keras's terms, which it reports and GradWeaver does
// not, are taken off. One Python run computes every case.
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
import { freeAll, numbersOf } from "../helpers/weight-models.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");
const COUNT = 6;

// [the layer, its options here, in Keras, the input's shape, its weights in Keras's order, and the
// regularizer of each: option here -> [option in Keras, class, factors]]
const L1 = ["L1", { "l1": 0.03 }];
const L2 = ["L2", { "l2": 0.05 }];
const L1L2 = ["L1L2", { "l1": 0.02, "l2": 0.04 }];
const KERNEL_AND_BIAS = { "kernelRegularizer": ["kernel_regularizer", ...L2], "biasRegularizer": ["bias_regularizer", ...L1] };
const CASES = [
    ["Dense", { "units": 3 }, { "units": 3 }, [4], ["kernel", "bias"], KERNEL_AND_BIAS],
    ["Dense", { "units": 3 }, { "units": 3 }, [4], ["kernel", "bias"], { "kernelRegularizer": ["kernel_regularizer", ...L1L2] }],
    ["Conv2D", { "filters": 2, "kernelSize": 2 }, { "filters": 2, "kernel_size": 2 }, [4, 4, 2], ["kernel", "bias"], { ...KERNEL_AND_BIAS, "kernelRegularizer": ["kernel_regularizer", ...L1L2] }],
    ["Embedding", { "inputDim": 5, "outputDim": 3 }, { "input_dim": 5, "output_dim": 3 }, [4], ["embeddings"], { "embeddingsRegularizer": ["embeddings_regularizer", ...L2] }],
    ["LSTM", { "units": 3 }, { "units": 3 }, [4, 2], ["kernel", "recurrentKernel", "bias"], { ...KERNEL_AND_BIAS, "recurrentRegularizer": ["recurrent_regularizer", ...L1L2] }]
];

const SCRIPT = `import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import keras
results = []
for case in json.load(open(sys.argv[1])):
    array = lambda given: np.array(given["values"], dtype="float32").reshape(given["shape"])
    regularizers = {name: getattr(keras.regularizers, kind)(**factors) for name, kind, factors in case["regularizers"]}
    model = keras.Sequential([keras.Input(case["x"]["shape"][1:]), getattr(keras.layers, case["layer"])(**case["options"], **regularizers)])
    model.set_weights([array(weight) for weight in case["weights"]])
    terms = float(sum(float(term) for term in model.losses))
    model.compile(optimizer=keras.optimizers.SGD(0.5), loss="mse")
    history = model.fit(array(case["x"]), array(case["y"]), batch_size=len(array(case["x"])), epochs=1, shuffle=False, verbose=0)
    results.append({"loss": history.history["loss"][0] - terms, "weights": [weight.flatten().tolist() for weight in model.get_weights()]})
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

const sizeOf = (shape) => shape.reduce((size, each) => size * each, 1);

// One step here: the case as Keras takes it, and the loss and the weights after the step.
async function stepHere([name, options, kerasOptions, shape, order, regularizers], random) {
    const given = Object.fromEntries(Object.entries(regularizers).map(([option, [, kind, factors]]) => [option, new gw.regularizers[kind](factors)]));
    const input = new gw.layers.Input({ shape });
    const layer = new gw.layers[name]({ "name": "layer", ...options, ...given }).connect(input);
    const model = await gw.model.create({ "inputs": [input], "outputs": [layer], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.5 }) });
    const numbers = (of, draw) => ({ "shape": of, "values": Array.from({ "length": sizeOf(of) }, draw) });
    const normal = () => Math.fround(random.normal());
    const { layers } = model.summary();
    const started = order.map((weight) => numbers(layers[1].weights.find((each) => each.name === `layer/${weight}`).shape, normal));
    const x = numbers([COUNT, ...shape], name === "Embedding" ? () => random.below(5) : normal);
    const y = numbers([COUNT, ...layers[1].outputShapes[0].slice(1)], normal);

    const tensors = Object.fromEntries(order.map((weight, index) => [`layer/${weight}`, new gw.data.Tensor(started[index].values, started[index].shape)]));
    await model.setWeights(tensors, { "strict": true });
    const part = ({ values, "shape": [, ...each] }, index) => new gw.data.Tensor(values.slice(index * sizeOf(each), (index + 1) * sizeOf(each)), each);
    const dataset = new gw.data.Dataset(async (index) => ({ "x": part(x, index), "y": part(y, index) }), { "batch": COUNT });
    dataset.add(...new Array(COUNT).keys());
    const [{ losses }] = await model.fit(dataset, { "epochs": 1 });
    const after = await model.getWeights();
    const weights = await numbersOf(after);
    [tensors, after].forEach(freeAll);
    await model.dispose();
    return {
        "case": { "layer": name, "options": kerasOptions, "regularizers": Object.values(regularizers), x, y, "weights": started },
        "loss": losses.train[0],
        "weights": order.map((weight) => weights[`layer/${weight}`])
    };
}

test("a step with L1, L2 and L1L2 agrees with Keras's", { "skip": problem ?? false }, async () => {
    const random = new Random(5, "regularizers");
    const here = [];
    for (const each of CASES) {
        here.push(await stepHere(each, random));
    }
    inKeras(here.map((each) => each.case)).forEach(({ loss, weights }, index) => {
        assertClose([here[index].loss], [loss], 1e-5);
        weights.forEach((values, weight) => assertClose(here[index].weights[weight], values, 1e-5));
    });
});
