// Graphs of older op versions (src/model/build/upgrade.js): a model saved while an op of the
// test's own had version 1 loads after version 2 replaced it, with each node of version 1 upgraded
// as that version says, and predicts and trains as before, bit for bit. A version without an
// upgrade loads but cannot run, and an upgrade that gives other shapes or dtypes is refused.
// Each file of tests runs in a process of its own, so these ops are seen by no other test.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { defineOp } from "../../../src/ops/registry.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Layer, Input, Dense } = gw.layers;
const { HeNormal } = gw.initializers;

const samples = waveSamples(48, 3);
const datasetOf = () => arrayDataset(samples, { "batch": 16 });
const same = { "shape": ([x]) => x, "dtype": ([x]) => x };

// Version 1 of each: "testShift" is x + 1, and its upgrade is version 2 with an offset of 1;
// "testFixed" has no upgrade; "testWrong" has one that gives float64 for float32.
defineOp({ "name": "testShift", "version": 1, "inputs": ["x"], ...same, "decompose": (ops, [x]) => ops.add(x, 1), "upgrade": (ops, [x]) => ops.testShift(x, 1) });
defineOp({ "name": "testFixed", "version": 1, "inputs": ["x"], ...same, "decompose": (ops, [x]) => ops.add(x, 1) });
defineOp({ "name": "testWrong", "version": 1, "inputs": ["x"], ...same, "decompose": (ops, [x]) => ops.add(x, 1), "upgrade": (ops, [x]) => ops.cast(ops.add(x, 1), "float64") });

// Version 2 of each: x + offset, 0 unless given.
function defineVersion2(name) {
    defineOp({
        name, "version": 2, "inputs": ["x"], ...same,
        "attrs": { "offset": { "type": "number", "default": 0 } },
        "args": ["offset"],
        "decompose": (ops, [x], { offset }) => ops.add(x, offset)
    });
}

// A layer that applies the op `op` to its input.
class Apply extends Layer {
    constructor({ op, ...options }) {
        super(options);
        this.op = op;
    }

    call([x], ops) {
        return ops[this.op](x);
    }
}

function modelOf(op) {
    const input = new Input({ "shape": [8] });
    const hidden = new Dense({ "units": 16, "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
    const applied = new Apply({ op, "name": "applied" }).connect(hidden);
    const output = new Dense({ "units": 2, "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(applied);
    return gw.model.create({
        "inputs": [input], "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
}

// What a model predicts for the first samples, then the losses of two epochs of training.
async function resultsOf(model) {
    using input = new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);
    using output = await model.predict(input);
    const predictions = Array.from(await output.data());
    return { predictions, "losses": (await model.fit(datasetOf(), { "epochs": 2 })).map((log) => log.losses.train[0]) };
}

// The nodes of op `op` in a model file's graph: [version, attrs].
function nodesOf(bytes, op) {
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
    return header.graph.nodes.filter((node) => node.op === op).map((node) => [node.version, node.attrs]);
}

test("a model saved with an older op version loads with its nodes upgraded, and runs as it did", async () => {
    // Saved while version 1 is the newest, and run then.
    const files = {};
    const before = {};
    for (const op of ["testShift", "testFixed", "testWrong"]) {
        const model = await modelOf(op);
        files[op] = await exportBytes(model);
        before[op] = await resultsOf(model);
        await model.dispose();
    }
    // One node in the training pass, one in the inference pass.
    assert.deepEqual(nodesOf(files.testShift, "testShift"), [[1, {}], [1, {}]]);
    for (const op of ["testShift", "testFixed", "testWrong"]) {
        defineVersion2(op);
    }

    // Loaded now: version 2 with an offset of 1 in its place, the same results bit for bit.
    const loaded = await gw.model.import(files.testShift);
    assert.deepEqual(nodesOf(await exportBytes(loaded), "testShift"), [[2, { "offset": 1 }], [2, { "offset": 1 }]]);
    assert.deepEqual(await resultsOf(loaded), before.testShift);
    await loaded.dispose();
    // A model made now gets version 2, whose offset is 0 unless given: not what version 1 computed.
    const made = await modelOf("testShift");
    assert.notDeepEqual((await resultsOf(made)).predictions, before.testShift.predictions);
    await made.dispose();

    // Without an upgrade, version 1 loads but cannot run; an upgrade must keep shapes and dtypes.
    await assert.rejects(gw.model.import(files.testFixed), /The graph uses version 1 of op "testFixed", which cannot run: this version of GradWeaver runs version 2, and version 1 has no upgrade to it\./);
    await assert.rejects(gw.model.import(files.testWrong), /The upgrade of version 1 of op "testWrong" gives float64 \[batch, 16\] for output 0, where the node has float32 \[batch, 16\]\./);
    assert.throws(() => defineOp({ "name": "testOther", "inputs": ["x"], ...same, "decompose": (ops, [x]) => x, "upgrade": "later" }), /"upgrade" must be a function/);
});
