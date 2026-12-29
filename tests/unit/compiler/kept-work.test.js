// The work of a step on its weights alone, kept between its runs (core/runtime/executable/
// kept-work.js), on "js" and "wasm": bit for bit with the interpreter, worked out again after each
// kind of write and only then, shared by two steps, a run with another store, freed at a write and
// at dispose(), given up where a memory limit needs the room, and what plan() says of it.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/registry.js";
import { bytesIn } from "../../../src/core/memory.js";
import { limitOf } from "../../../src/core/memory-limit.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel, LEARNING_RATE } from "../../../src/model/build/index.js";
import { storeFor } from "../../../src/model/replica.js";
import { withPrecision } from "../../../src/precision/uniform.js";
import { assertSameValues } from "../../helpers/helpers.js";

const BACKENDS = ["js", "wasm"];

// A resource of `backend` whose device counts the units its plans run (`device.timing`).
async function resourceOf(backend) {
    const resource = await gw.backend.addResource({ backend });
    const { device } = getResource(resource);
    const counter = { "units": 0 };
    device.timing = { "record": () => counter.units++ };
    return { resource, device, backend, counter };
}

// A model of a Dense layer, a batch normalization and another Dense layer, in `precision`.
function normalized(precision = "float32", units = [40, 3]) {
    const input = new gw.layers.Input({ "shape": [6] });
    let x = new gw.layers.Dense({ "units": units[0], "name": "first" }).connect(input);
    x = new gw.layers.BatchNormalization({ "name": "norm" }).connect(x);
    x = new gw.layers.Dense({ "units": units[1], "name": "last" }).connect(x);
    return withPrecision(buildModel({ "inputs": [input], "outputs": [x], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }), precision, { "parallel": false });
}

const random = new Random(3, "kept-work");
const numbers = (count) => Array.from({ "length": count }, () => random.normal());
const featuresOf = (built, batch = 4) => ({ [built.inputNames[0]]: new Tensor(numbers(batch * 6), [batch, 6]) });
const trainingFeeds = (built) => ({ ...featuresOf(built), [built.targetNames[0]]: new Tensor(numbers(12), [4, 3]), [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" }) });

// Runs `step` compiled and in the interpreter, on its own store and the interpreter's: the results
// agree bit for bit. Resolves to the number of units the device ran.
async function agrees(target, executable, built, step, { store, reference, feeds = featuresOf(built) }, label) {
    const expected = run(built.graph, { feeds, "fetches": step.fetches, "variables": reference, "assign": step.assigns ?? [] });
    const before = target.counter.units;
    const actual = await executable.run({ feeds, "variables": store });
    actual.forEach((result, index) => assertSameValues(result[VALUES], expected[index][VALUES], `${label}, result ${index}`));
    return target.counter.units - before;
}

for (const backend of BACKENDS) {
    test(`"${backend}": a prediction keeps its weights' work, bit for bit with the interpreter, and works it out again after each kind of write alone`, async () => {
        const target = await resourceOf(backend);
        for (const precision of ["float32", "bfloat16"]) {
            const built = normalized(precision);
            const stores = { "store": storeFor(built.graph, target.device), "reference": new VariableStore(built.graph) };
            const predict = new Executable(built.graph, built.predict, { ...target, "hoisting": true });
            const train = new Executable(built.graph, built.train, target);
            const { nodes, kept } = predict.plan(4);
            assert.ok(kept.length > 0, `${precision}: work kept`);
            const all = nodes.length + kept.length;
            const label = (what) => `${backend}, ${precision}, ${what}`;
            assert.equal(await agrees(target, predict, built, built.predict, stores, label("first")), all, label("the first run works it out"));
            assert.equal(await agrees(target, predict, built, built.predict, stores, label("again")), nodes.length, label("the next takes it"));
            // The variance's square root is kept in either precision, a float32 kernel not.
            const variance = Float32Array.from(numbers(40), Math.abs);
            for (const write of ["set", "place"]) {
                stores.store[write]("norm/movingVariance", variance.slice());
                stores.reference.set("norm/movingVariance", variance.slice());
                assert.equal(await agrees(target, predict, built, built.predict, stores, label(write)), all, label(`${write}() outdates it`));
            }
            const kernel = Float32Array.from(numbers(6 * 40));
            stores.store.set("first/kernel", kernel.slice());
            stores.reference.set("first/kernel", kernel);
            const read = precision === "bfloat16";
            assert.equal(await agrees(target, predict, built, built.predict, stores, label("kernel")), read ? all : nodes.length, label(`a weight it ${read ? "reads" : "does not read"}`));
            await agrees(target, train, built, built.train, { ...stores, "feeds": trainingFeeds(built) }, label("training"));
            assert.equal(await agrees(target, predict, built, built.predict, stores, label("trained")), all, label("a training step outdates it"));
            assert.equal(await agrees(target, predict, built, built.predict, stores, label("trained again")), nodes.length, label("and once"));
            predict.dispose();
            train.dispose();
            stores.store.dispose();
        }
    });

    test(`"${backend}": steps share the values they keep, and a run with another store works them out from its own`, async () => {
        const target = await resourceOf(backend);
        const built = normalized("bfloat16");
        const stores = { "store": storeFor(built.graph, target.device), "reference": new VariableStore(built.graph) };
        const predict = new Executable(built.graph, built.predict, target);
        const evaluate = new Executable(built.graph, built.evaluate, target);
        const evaluation = { ...stores, "feeds": { ...featuresOf(built), [built.targetNames[0]]: new Tensor(numbers(12), [4, 3]) } };
        await agrees(target, predict, built, built.predict, stores, "predict");
        assert.equal(await agrees(target, evaluate, built, built.evaluate, evaluation, "evaluate"), evaluate.plan(4).nodes.length, "the evaluation takes the prediction's values");

        const other = { "store": storeFor(built.graph, target.device), "reference": new VariableStore(built.graph) };
        const kernel = Float32Array.from(numbers(6 * 40));
        other.store.set("first/kernel", kernel.slice());
        other.reference.set("first/kernel", kernel);
        const { nodes, kept } = predict.plan(4);
        for (const [label, given] of [["other", other], ["first again", stores], ["other again", other]]) {
            assert.equal(await agrees(target, predict, built, built.predict, given, label), nodes.length + kept.length, `${label}: worked out from its store`);
        }
        [predict, evaluate].forEach((executable) => executable.dispose());
        [stores.store, other.store].forEach((store) => store.dispose());
    });
}

test("the values kept are counted, freed at a write to a weight they come from and at dispose(), and plan() says what they are", async () => {
    const target = await resourceOf("wasm");
    const { resource } = target;
    const before = bytesIn(resource);
    const built = normalized("bfloat16", [400, 300]);
    const stores = { "store": storeFor(built.graph, target.device), "reference": new VariableStore(built.graph) };
    const predict = new Executable(built.graph, built.predict, target);
    assert.equal(predict.plan(4).keptMemory, 0, "nothing kept before a run");
    await agrees(target, predict, built, built.predict, stores, "predict");
    const { keptMemory, kept } = predict.plan(4);
    // Each weight in bfloat16 (held in a Float32Array), and the batch normalization's work.
    const weights = 6 * 400 + 400 + 400 * 300 + 300;
    assert.ok(keptMemory >= 4 * weights && keptMemory < 4 * weights + 4 * 6 * 400, `${keptMemory} bytes kept`);
    assert.ok(kept.some((node) => node.op === "cast"), "the casts are listed apart");

    // A write frees what was worked out from the weight written: its cast, 4 bytes each.
    const held = bytesIn(resource);
    stores.store.set("last/kernel", new Float32Array(400 * 300));
    stores.reference.set("last/kernel", new Float32Array(400 * 300));
    assert.equal(predict.plan(4).keptMemory, keptMemory - 4 * 400 * 300, "a write frees what comes from the weight");
    assert.equal(bytesIn(resource), held - 4 * 400 * 300, "and its memory");
    await agrees(target, predict, built, built.predict, stores, "after the write");
    predict.dispose();
    stores.store.dispose();
    assert.equal(bytesIn(resource), before, "dispose() frees them");

    const off = new Executable(built.graph, built.predict, { ...target, "hoisting": false });
    assert.deepEqual([off.plan(4).kept, off.plan(4).keptMemory], [[], 0], "hoisting: false keeps nothing");
    off.dispose();
});

test("a resource's memory limit gives the values kept up where it needs the room, and they are worked out again", async () => {
    // A limit from the start, which knows what it can take back, lowered below.
    const resource = await gw.backend.addResource({ "backend": "wasm", "memory": "1GB" });
    const target = { resource, "device": getResource(resource).device, "backend": "wasm", "counter": { "units": 0 } };
    target.device.timing = { "record": () => target.counter.units++ };
    const first = normalized("bfloat16", [400, 300]);
    const second = normalized("bfloat16", [400, 300]);
    const stores = [first, second].map((built) => ({ "store": storeFor(built.graph, target.device), "reference": new VariableStore(built.graph) }));
    const predicts = [first, second].map((built) => new Executable(built.graph, built.predict, target));
    await agrees(target, predicts[0], first, first.predict, stores[0], "first");
    const kept = predicts[0].plan(4).keptMemory;
    await agrees(target, predicts[1], second, second.predict, stores[1], "second");
    // Room for all but some of the first's values: the second's, worked out again after a write,
    // take it from them.
    limitOf(resource).bytes = bytesIn(resource) - kept / 2;
    stores[1].store.set("last/kernel", new Float32Array(400 * 300));
    stores[1].reference.set("last/kernel", new Float32Array(400 * 300));
    await agrees(target, predicts[1], second, second.predict, stores[1], "second after a write");
    assert.equal(predicts[0].plan(4).keptMemory, 0, "the first's values are given up");
    assert.equal(predicts[1].plan(4).keptMemory, kept, "the second's are kept");
    const { nodes } = predicts[0].plan(4);
    assert.ok(await agrees(target, predicts[0], first, first.predict, stores[0], "first again") > nodes.length, "and worked out again");
    predicts.forEach((executable) => executable.dispose());
    stores.forEach(({ store }) => store.dispose());
});
